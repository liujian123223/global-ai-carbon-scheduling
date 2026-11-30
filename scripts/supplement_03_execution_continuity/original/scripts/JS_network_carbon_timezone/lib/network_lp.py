"""Common hourly LP: vectorized assembly, fixed service and complete-input readiness."""
import math
from time import perf_counter
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from batch_service import PROTOCOL, decode
from failure_diagnostics import lp_failure
from annual_assembly import interval_minimum, candidate_upper_bound, assemble
from transmission_carbon import account_schedule

NUMERICS = 'row_coefficient_rhs_scaling_v5'
ACCEPTANCE_TOLERANCE = 1e-7


class Rows:
    def __init__(self, rhs=()):
        self.rows, self.cols, self.data = [], [], []
        self.rhs = np.asarray(rhs, float)

    def extend(self, rows, cols, values):
        self.rows.append(np.asarray(rows, dtype=np.int64))
        self.cols.append(np.asarray(cols, dtype=np.int64))
        self.data.append(np.asarray(values, dtype=float))

    def matrix(self, n):
        self.rows = np.concatenate(self.rows) if self.rows else np.empty(0, np.int64)
        self.cols = np.concatenate(self.cols) if self.cols else np.empty(0, np.int64)
        self.data = np.concatenate(self.data) if self.data else np.empty(0)
        self.original = sparse.coo_matrix((self.data, (self.rows, self.cols)),
                                         shape=(len(self.rhs), n)).tocsr()
        maximum = np.asarray(abs(self.original).max(axis=1).toarray()).ravel() if n else np.zeros(len(self.rhs))
        # Positive row scaling preserves the exact feasible set. Never replace a
        # tiny residual capacity with extra capacity, or divide solely by it.
        self.scale = np.maximum(abs(self.rhs), maximum)
        self.scale[self.scale == 0] = 1.
        return sparse.diags(1. / self.scale) @ self.original, self.rhs / self.scale


def occupied_hours(begin, end, horizon):
    return range(max(0, math.floor(begin)), min(horizon, math.ceil(end))) if end > begin else range(0)


def execution_hours(release, ready, delay, horizon, policy):
    if policy not in ('joint', 'sm'):
        raise ValueError('Unknown execution policy: ' + policy)
    first = max(int(release), math.floor(ready))
    last = min(horizon - 1, int(release + delay))
    if policy == 'sm':
        return (first,) if first <= last else ()
    return range(first, last + 1)


def _variables(source, allowed, capacity, cost, delays, q, propagation_h, out_gb, in_gb,
               per_gpu_gb_per_hour, mode, gpu_id, policy, variable_limit,
               network_carbon_tco2_per_gb=None, include_transmission_in_objective=True):
    """Keep the original group/destination/hour order and identical candidate masks."""
    K, C, R, H = source.shape
    groups = np.column_stack(np.where(np.any(source > 1e-12, axis=2)))
    upper_count = candidate_upper_bound(groups, allowed, delays, H, policy)
    # Allocate once. The limit still applies to ACTUAL candidates, not the upper bound.
    allocation = min(upper_count, variable_limit)
    records = np.empty((allocation, 7), dtype=np.float64)
    objectives = np.empty(allocation, dtype=np.float64)
    equality_groups = np.empty(allocation, dtype=np.int32 if len(groups) < 2**31 else np.int64)
    destinations_by_origin = [np.flatnonzero(row) for row in allowed]
    clock = np.arange(H)[None, :]
    zero_gpu_groups, n = 0, 0
    for group, (task, origin, release) in enumerate(groups):
        demand = source[task, origin, :, release]
        active = demand > 0
        unmapped = demand[gpu_id] <= 1e-12 and mode == 'finite' and q[task] > 0
        zero_gpu_groups += int(unmapped)
        destinations = destinations_by_origin[origin]
        if unmapped:
            destinations = destinations[destinations == origin]
        cross = destinations != origin
        lag = np.where(cross, propagation_h[origin, destinations], 0.) if mode != 'no_network' else np.zeros(len(destinations))
        volume = np.where(cross, q[task] * demand[gpu_id], 0.) if mode == 'finite' else np.zeros(len(destinations))
        rate = np.where(volume > 0, per_gpu_gb_per_hour * demand[gpu_id], 0.)
        duration = np.divide(volume, rate, out=np.zeros_like(rate), where=rate > 0)
        ready = release + duration + lag
        if H > 96:
            outgoing = interval_minimum(out_gb, np.full(len(destinations), origin),
                np.full(len(destinations), release), np.ceil(release + duration))
            incoming = interval_minimum(in_gb, destinations, np.floor(release + lag),
                np.where(duration > 0, np.ceil(ready), np.floor(release + lag)))
        else:
            send_mask = (clock >= release) & (clock < np.minimum(H, np.ceil(release + duration))[:, None])
            recv_mask = ((clock >= np.floor(release + lag)[:, None]) &
                         (clock < np.minimum(H, np.ceil(ready))[:, None]) & (duration[:, None] > 0))
            outgoing = np.min(np.where(send_mask, out_gb[origin], np.inf), axis=1)
            incoming = np.min(np.where(recv_mask, in_gb[destinations], np.inf), axis=1)
        route_upper = np.divide(np.minimum(outgoing, incoming), rate,
                                out=np.full_like(rate, np.inf), where=rate > 0)
        legal_route = ((volume == 0) | (rate > 0)) & ((rate == 0) | ((outgoing > 0) & (incoming > 0)))
        last = min(H - 1, int(release + delays[task]))
        if policy == 'joint':
            hours = np.arange(release, last + 1)
            route = np.repeat(np.arange(len(destinations)), len(hours))
            hour = np.tile(hours, len(destinations))
        else:
            route = np.arange(len(destinations))
            hour = np.maximum(release, np.floor(ready)).astype(int)
        legal = legal_route[route] & (hour <= last) & (hour < H)
        route, hour = route[legal], hour[legal]
        dest = destinations[route]
        available = hour + 1 - np.maximum(hour, ready[route])
        cap = capacity[dest, :, hour][:, active]
        upper = np.minimum(1., np.min(cap * available[:, None] / demand[active], axis=1))
        upper = np.minimum(upper, route_upper[route])
        keep = (available > 1e-12) & np.all(cap > 0, axis=1) & (upper > 1e-12)
        route, hour, dest, available = route[keep], hour[keep], dest[keep], available[keep]
        count = len(hour)
        if not count:
            raise ValueError(f'No legal assignment for type/origin/hour {task}/{origin}/{release}')
        n += count
        if n > variable_limit:
            raise ValueError(f'Hourly LP exceeds variable limit {variable_limit}')
        transfer_unit = np.divide(rate[route], volume[route], out=np.zeros(count), where=volume[route] > 0)
        target = slice(n - count, n)
        records[target] = np.column_stack((np.full(count, task), np.full(count, origin),
            np.full(count, release), dest, hour, available, transfer_unit))
        objectives[target] = np.einsum('ij,j->i', cost[dest, :, hour], demand, optimize=False)
        if network_carbon_tco2_per_gb is not None and include_transmission_in_objective:
            # The variable is a workload share. Charge the full-assignment bytes
            # here; the LP share multiplies both DC and WAN costs exactly once.
            objectives[target] += volume[route] * network_carbon_tco2_per_gb[origin, dest, release]
        equality_groups[target] = group
    return records[:n], objectives[:n], equality_groups[:n], len(groups), zero_gpu_groups


def _port_terms(rows, columns, countries, begin, end, rate, offset, horizon):
    first = np.maximum(0, np.floor(begin)).astype(np.int64)
    last = np.minimum(horizon, np.ceil(end)).astype(np.int64)
    counts = np.where((rate > 0) & (end > begin), np.maximum(last - first, 0), 0)
    expanded = np.repeat(np.arange(len(columns)), counts)
    if not expanded.size:
        return
    hours = first[expanded] + np.arange(len(expanded)) - np.repeat(np.cumsum(counts) - counts, counts)
    rows.extend(offset + countries[expanded] * horizon + hours, columns[expanded], rate[expanded])


def solve_network_window(*args, physical_capacity_limits=None, **options):
    # The default path is byte-for-byte the original numerical implementation.
    # Put retries below the SM adapter so its rolling iterator advances ONCE.
    if physical_capacity_limits is None:
        return _solve_network_window_once(*args, **options)
    from daynight_numerics import solve_with_physical_retry
    return solve_with_physical_retry(_solve_network_window_once, args, options, physical_capacity_limits)


def _solve_network_window_once(source, allowed, capacity, cost, delays, q, propagation_h,
                         out_gb, in_gb, *, per_gpu_gb_per_hour, step_minutes=60,
                         mode='finite', gpu_id=1, solver_options=None,
                         variable_limit=3000000, lp_method='highs', policy='joint',
                         retain_transfer_details=True, network_carbon_tco2_per_gb=None,
                         network_energy_kwh_per_gb=None, include_transmission_in_objective=True):
    start = perf_counter()
    if step_minutes != 60 or mode not in ('finite', 'rtt_only', 'no_network'):
        raise ValueError('Use the hourly grid and a supported network mode')
    if policy not in ('joint', 'sm'):
        raise ValueError('Unsupported scheduling policy')
    source, capacity, cost = map(lambda x: np.asarray(x, float), (source, capacity, cost))
    q, propagation_h, out_gb, in_gb = map(lambda x: np.asarray(x, float), (q, propagation_h, out_gb, in_gb))
    allowed, delays = np.asarray(allowed, bool), np.asarray(delays, int)
    K, C, R, H = source.shape
    if (network_carbon_tco2_per_gb is None) != (network_energy_kwh_per_gb is None):
        raise ValueError('Supply both network energy and carbon coefficients, or neither')
    if network_carbon_tco2_per_gb is not None:
        network_carbon_tco2_per_gb = np.asarray(network_carbon_tco2_per_gb, float)
        network_energy_kwh_per_gb = np.asarray(network_energy_kwh_per_gb, float)
        for values, shape in ((network_carbon_tco2_per_gb, (C,C,H)), (network_energy_kwh_per_gb, (C,C))):
            if values.shape != shape or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError('Invalid transmission coefficient dimensions or values')
            if np.any(values[np.arange(C), np.arange(C)] != 0):
                raise ValueError('Local assignment must have zero incremental WAN coefficient')
    if capacity.shape != (C, R, H) or cost.shape != capacity.shape:
        raise ValueError('Unexpected hourly resource dimensions')
    if out_gb.shape != (C, H) or in_gb.shape != (C, H) or allowed.shape != (C, C):
        raise ValueError('Unexpected network dimensions')
    if q.shape != (K,) or delays.shape != (K,) or propagation_h.shape != (C, C):
        raise ValueError('Unexpected type/propagation dimensions')
    for value in (source, capacity, cost, q, propagation_h, out_gb, in_gb, per_gpu_gb_per_hour):
        if not np.isfinite(value).all():
            raise ValueError('Non-finite model input')
    if any(np.any(np.asarray(v) < 0) for v in
           (source, capacity, q, propagation_h, out_gb, in_gb, per_gpu_gb_per_hour, delays)):
        raise ValueError('Negative workload, resources or network parameters')
    records, costs, groups, group_count, zero_gpu_groups = _variables(source, allowed, capacity,
        cost, delays, q, propagation_h, out_gb, in_gb, per_gpu_gb_per_hour, mode, gpu_id, policy, variable_limit,
        network_carbon_tco2_per_gb, include_transmission_in_objective)
    n = len(records)
    cap_count, port_count = C * R * H, C * H
    ub = Rows(np.concatenate((capacity.ravel(), out_gb.ravel(), in_gb.ravel())))
    assignments = []
    objective = conservation = inequality = iterations = solver_seconds = validation_seconds = 0.
    raw_bound_violation = physical_excess = 0.
    if n:
        E, d, U, b, ub = assemble(source, records, groups, group_count, capacity,
            q, propagation_h, out_gb, in_gb, per_gpu_gb_per_hour, mode, gpu_id)
        build_seconds = perf_counter() - start
        options = dict(solver_options or {})
        options.setdefault('primal_feasibility_tolerance', 1e-9)
        options.setdefault('dual_feasibility_tolerance', 1e-9)
        solve_start = perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads', category=OptimizeWarning)
            result = linprog(costs / max(float(np.max(abs(costs))), 1e-15), A_ub=U, b_ub=b,
                             A_eq=E, b_eq=d, bounds=(0., 1.), method=lp_method, options=options)
        solver_seconds = perf_counter() - solve_start
        check_start = perf_counter()
        if not result.success:
            raise lp_failure('Common hourly network LP failed: ' + result.message,
                result, E, d, U, b, ub, source, records, policy, options, lp_method)
        raw = np.asarray(result.x)
        raw_bound_violation = float(max(0., -raw.min(), raw.max() - 1.))
        values = np.maximum(raw, 0.)
        conservation = float(np.max(abs(E @ values - d), initial=0.))
        inequality = float(np.max(U @ values - b, initial=0.))
        if not np.isfinite(values).all() or max(conservation, inequality, raw_bound_violation) > ACCEPTANCE_TOLERANCE:
            raise lp_failure('Common hourly LP exceeds feasibility tolerance',
                result, E, d, U, b, ub, source, records, policy, options, lp_method)
        objective, iterations = float(costs @ values), int(result.nit)
        positive = np.flatnonzero(values > 0)
        for index in positive:
            k, o, t, j, h = records[index, :5].astype(int)
            share, available, unit = values[index], records[index, 5], records[index, 6]
            assignments.append((k, o, t, j, h, float(share), float(share / available), float(share * unit)))
        validation_seconds = perf_counter() - check_start
        # Only row scales and decoded assignments are needed after validation.
        del E, d, U, b, raw, values, positive, result
        ub.original = ub.data = None
    else:
        build_seconds = perf_counter() - start
        ub.scale = np.maximum(ub.rhs, 1.)
    del records, costs, groups
    decode_start = perf_counter()
    result = decode(source, assignments, propagation_h, q, mode, gpu_id,
                    retain_transfer_details=retain_transfer_details)
    energy_kwh = network_tco2 = 0.
    if network_carbon_tco2_per_gb is not None:
        energy_kwh, network_tco2 = account_schedule(result['schedule'],
            network_carbon_tco2_per_gb, network_energy_kwh_per_gb)
    frame = result['schedule']
    dc_tco2 = 0.
    if not frame.empty:
        k, o, t, j, h = (frame[name].to_numpy(dtype=int) for name in (
            'movable_type_id', 'source_country_id', 'source_hour', 'execution_country_id', 'execution_hour'))
        dc_tco2 = float(np.sum(np.einsum('ij,ij->i', source[k,o,:,t], cost[j,:,h]) * frame.share.to_numpy()))
    expected = dc_tco2 + (network_tco2 if include_transmission_in_objective else 0.)
    if not np.isclose(objective, expected, rtol=1e-8, atol=1e-10):
        raise RuntimeError('LP objective does not reconcile with independent DC/WAN schedule accounting')
    # Decoded reservations and solver verification use the SAME row scale.
    scales = (ub.scale[:cap_count].reshape(C, R, H),
              ub.scale[cap_count:cap_count + port_count].reshape(C, H),
              ub.scale[cap_count + port_count:].reshape(C, H))
    for (key, limit), scale in zip((('reserved_resource_hours', capacity),
            ('reserved_out_gb', out_gb), ('reserved_in_gb', in_gb)), scales):
        excess = result[key] - limit
        error = float(np.max(excess / scale, initial=0.))
        if error > ACCEPTANCE_TOLERANCE:
            raise RuntimeError(f'Decoded fixed-rate schedule exceeds {key}: {error}')
        inequality = max(inequality, error)
        physical_excess = max(physical_excess, float(np.max(excess, initial=0.)))
    result['info'] = dict(status=0, message='Common hourly fixed-bandwidth LP solved.',
        variables=n, objective=objective, conservation_error=conservation, inequality_error=inequality,
        dc_objective_tco2=dc_tco2, transmission_carbon_tco2=network_tco2,
        transmission_energy_kwh=energy_kwh, evaluated_total_objective_tco2=dc_tco2 + network_tco2,
        transmission_in_objective=bool(network_carbon_tco2_per_gb is not None and include_transmission_in_objective),
        raw_bound_violation=raw_bound_violation, max_constraint_excess_original_units=physical_excess,
        full_input_before_compute_error_h=result['time_error_h'], migration_gb=float(result['out_gb'].sum()),
        zero_gpu_groups_forced_local=zero_gpu_groups, numerical_grid_minutes=60,
        service_protocol=PROTOCOL, numerics_protocol=NUMERICS, network_solver='scipy_highs',
        solver_iterations=iterations, execution_policy=policy, per_gpu_gb_per_hour=float(per_gpu_gb_per_hour),
        reservation_scope='hours_overlapping_fixed_transfer_interval',
        baseline_relation='same_LP_objective_resources_and_service_only_execution_options_differ',
        matrix_build_seconds=build_seconds, solver_seconds=solver_seconds,
        validation_seconds=validation_seconds, decode_seconds=perf_counter() - decode_start,
        window_total_seconds=perf_counter() - start, positive_assignments=len(assignments))
    return result
