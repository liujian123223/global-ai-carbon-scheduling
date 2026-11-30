"""Bounded temporary storage; identical columns, coefficients and row scaling.

No variable aggregation, precision reduction, heuristic pruning or time splitting.
The CSC matrices retain ascending row indices within each original LP column.
"""
from types import SimpleNamespace
import numpy as np
from scipy import sparse

CHUNK = 250_000


def interval_minimum(values, countries, first, last):
    horizon = values.shape[1]
    first = np.clip(first, 0, horizon).astype(np.int64)
    last = np.clip(last, 0, horizon).astype(np.int64)
    counts = np.maximum(last - first, 0)
    width = int(np.max(counts, initial=0))
    if not width:
        return np.full(len(counts), np.inf)
    slots = first[:, None] + np.arange(width)[None, :]
    selected = values[countries[:, None], np.minimum(slots, horizon - 1)]
    return np.min(np.where(slots < last[:, None], selected, np.inf), axis=1)


def candidate_upper_bound(groups, allowed, delays, horizon, policy):
    if not len(groups):
        return 0
    destinations = allowed.sum(axis=1, dtype=np.int64)[groups[:, 1]]
    hours = np.minimum(delays[groups[:, 0]] + 1, horizon - groups[:, 2])
    return int(np.sum(destinations * (hours if policy == 'joint' else 1), dtype=np.int64))


def _column_parts(source, records, q, propagation, rate_per_gpu, mode, gpu_id):
    task, origin, release, dest, hour = records[:, :5].astype(np.int64).T
    demand = source[task, origin, :, release]
    volume = np.where(dest != origin, q[task] * demand[:, gpu_id], 0.) if mode == 'finite' else np.zeros(len(records))
    rate = np.where(volume > 0, rate_per_gpu * demand[:, gpu_id], 0.)
    duration = np.divide(volume, rate, out=np.zeros(len(records)), where=rate > 0)
    lag = np.where(dest != origin, propagation[origin, dest], 0.) if mode != 'no_network' else np.zeros(len(records))
    return origin, release, dest, hour, demand, rate, duration, lag


def _interval_bounds(begin, end, rate, horizon):
    first = np.maximum(0, np.floor(begin)).astype(np.int64)
    last = np.minimum(horizon, np.ceil(end)).astype(np.int64)
    counts = np.where((rate > 0) & (end > begin), np.maximum(last - first, 0), 0)
    return first, counts


def assemble(source, records, groups, group_count, capacity, q, propagation,
             out_gb, in_gb, rate_per_gpu, mode, gpu_id):
    """Create the same LP without global COO triplets or N-by-R temporaries."""
    _, countries, resources, horizon = source.shape
    n = len(records)
    cap_count, port_count = countries * resources * horizon, countries * horizon
    rhs = np.concatenate((capacity.ravel(), out_gb.ravel(), in_gb.ravel()))
    counts = np.empty(n, dtype=np.int64)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        origin, release, dest, hour, demand, rate, duration, lag = _column_parts(
            source, records[start:stop], q, propagation, rate_per_gpu, mode, gpu_id)
        _, sending = _interval_bounds(release, release + duration, rate, horizon)
        _, receiving = _interval_bounds(release + lag, release + duration + lag, rate, horizon)
        counts[start:stop] = np.count_nonzero(demand, axis=1) + sending + receiving
    nnz = int(counts.sum(dtype=np.int64))
    index_type = np.int32 if max(nnz, n, len(rhs), group_count) < np.iinfo(np.int32).max else np.int64
    indptr = np.empty(n + 1, dtype=index_type)
    indptr[0] = 0
    np.cumsum(counts, dtype=index_type, out=indptr[1:])
    del counts
    indices = np.empty(nnz, dtype=index_type)
    data = np.empty(nnz, dtype=np.float64)
    maximum = np.zeros(len(rhs))
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        rec = records[start:stop]
        origin, release, dest, hour, demand, rate, duration, lag = _column_parts(
            source, rec, q, propagation, rate_per_gpu, mode, gpu_id)
        positions = indptr[start:stop].astype(np.int64)

        def put(mask, rows, coefficients):
            where = positions[mask]
            indices[where] = rows[mask]
            data[where] = coefficients[mask]
            np.maximum.at(maximum, rows[mask], coefficients[mask])
            positions[mask] += 1

        for resource in range(resources):
            amount = demand[:, resource] / rec[:, 5]
            put(amount != 0, (dest * resources + resource) * horizon + hour, amount)
        for country, begin, end, offset in (
                (origin, release, release + duration, cap_count),
                (dest, release + lag, release + duration + lag, cap_count + port_count)):
            first, count = _interval_bounds(begin, end, rate, horizon)
            for slot in range(int(np.max(count, initial=0))):
                put(count > slot, offset + country * horizon + first + slot, rate)
        if not np.array_equal(positions, indptr[start + 1:stop + 1]):
            raise RuntimeError('Sparse assembly count mismatch')
    original = sparse.csc_matrix((data, indices, indptr), shape=(len(rhs), n), copy=False)
    scale = np.maximum(abs(rhs), maximum)
    scale[scale == 0] = 1.
    inverse = 1. / scale
    normalized = np.empty_like(data)
    for start in range(0, nnz, CHUNK):
        stop = min(nnz, start + CHUNK)
        # Match diags(1/scale) @ original: multiplication, not division.
        normalized[start:stop] = data[start:stop] * inverse[indices[start:stop]]
    U = sparse.csc_matrix((normalized, indices, indptr), shape=original.shape, copy=False)
    E = sparse.csc_matrix((np.ones(n), groups.astype(index_type, copy=False),
                           np.arange(n + 1, dtype=index_type)), shape=(group_count, n))
    evidence = SimpleNamespace(original=original, data=data, rhs=rhs, scale=scale)
    return E, np.ones(group_count), U, rhs / scale, evidence
