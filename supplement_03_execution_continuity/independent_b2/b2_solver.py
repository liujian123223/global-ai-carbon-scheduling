"""Whole observed profiles, with independent resource vectors (no aggregate ratios).

Keep the existing B destination/offset/full-hour rule and original WAN model.
Build physical constraints directly on profile placements, rather than linking
placements to an aggregate CPU/GPU/memory share variable.
"""
from time import perf_counter
import math
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from bound_solver import retain_small_coefficients, audit
from batch_service import interval_bytes
from transmission_carbon import account_schedule
from common import write_json


def _network_rows(unit, destination, H, resource_rows, port_rows, q, rate, propagation):
    """Same full-rate reservation in every overlapping hour as original B."""
    origin, kind = unit['origin'], unit['type_id']
    if origin == destination:
        return np.empty(0, dtype=int), np.empty(0), 0.
    duration, lag = float(q[kind] / rate), float(propagation[origin, destination])
    rows, values = [], []
    for h, gpu in zip(unit['hours'], unit['load'][1]):
        if q[kind] * gpu <= 0:
            continue
        for country, begin, end, offset in (
            (origin, float(h), h + duration, resource_rows),
            (destination, h + lag, h + duration + lag, resource_rows + port_rows)):
            if begin < 0 or end > H + 1e-10:
                raise ValueError('Input-transfer interval lies outside the shared accounting horizon.')
            for hour in range(max(0, math.floor(begin)), min(H, math.ceil(end))):
                if min(end, hour + 1.) > max(begin, float(hour)):
                    rows.append(offset + country * H + hour)
                    values.append(float(rate * gpu))
    return np.asarray(rows, dtype=int), np.asarray(values), duration + lag


def decode_choices(source, units, choices, q, propagation, rate, carbon, energy):
    """Decode using each profile's actual hourly vector, never an aggregate share."""
    _, C, _, H = source.shape
    load = np.zeros_like(source)
    reserved = np.zeros_like(source[0])
    sent, received = np.zeros((C, H)), np.zeros((C, H))
    outgoing, incoming = np.zeros((C, H)), np.zeros((C, H))
    records, placements = [], []
    grouped = {}
    for unit, (destination, shift) in zip(units, choices):
        kind, origin = unit['type_id'], unit['origin']
        hours, amounts = unit['hours'], unit['load']
        cross = origin != destination
        lag = float(propagation[origin, destination]) if cross else 0.
        duration = float(q[kind] / rate) if cross else 0.
        for index, h in enumerate(hours):
            h, execution = int(h), int(h + shift)
            demand = amounts[:, index]
            volume = float(q[kind] * demand[1]) if cross else 0.
            send_end = h + (duration if volume > 0 else 0.)
            ready = send_end + lag
            if ready > execution + 1e-9:
                raise RuntimeError('B2 input is not ready before full-hour execution.')
            load[kind, destination, :, execution] += demand
            reserved[destination, :, execution] += demand
            if volume > 0:
                interval_bytes(sent, outgoing, origin, h, send_end, rate * demand[1])
                interval_bytes(received, incoming, destination, h + lag, ready, rate * demand[1])
            records.append(dict(profile=unit['key'], movable_type_id=kind,
                movable_task_type=unit['task_type'], source_country_id=origin, source_hour=h,
                execution_country_id=destination, execution_hour=execution, execution_slot=execution,
                delay_hours=shift, share=1., share_basis='this_profile_hour_not_aggregate_group',
                input_complete_h=ready, execution_start_h=float(execution), execution_end_h=float(execution+1),
                input_gb=volume, compute_fraction_rate_per_hour=1.,
                cpu_resource_hours=float(demand[0]), gpu_equivalent_hours=float(demand[1]),
                memory_resource_hours=float(demand[2]), storage_resource_hours=float(demand[3])))
            key = (kind, origin, h, destination, execution)
            if key not in grouped:
                grouped[key] = np.zeros(len(demand))
            grouped[key] += demand
        placements.append(dict(profile=unit['key'], task_type=unit['task_type'], type_id=kind,
            origin=origin, destination=destination, shift_hours=shift,
            first_source_hour=int(hours[0]), last_source_hour=int(hours[-1]),
            first_execution_hour=int(hours[0]+shift), last_execution_hour=int(hours[-1]+shift),
            observed_hours=len(hours), gpu_equivalent_hours=float(amounts[1].sum())))
    frame = pd.DataFrame(records)
    wan_energy, wan_carbon = account_schedule(frame, carbon, energy)
    ratio_spread = 0.
    for (kind, origin, h, _, _), placed in grouped.items():
        demand = source[kind, origin, :, h]
        fractions = placed[demand > 0] / demand[demand > 0]
        ratio_spread = max(ratio_spread, float(np.ptp(fractions)))
    return dict(load=load, reserved_resource_hours=reserved, out_gb=sent, in_gb=received,
        reserved_out_gb=outgoing, reserved_in_gb=incoming, schedule=frame,
        time_error_h=0., profile_choices=placements, transmission_energy_kwh=wan_energy,
        transmission_carbon_tco2=wan_carbon, aggregate_resource_fraction_max_spread=ratio_spread)


def solve_b2(source, allowed, capacity, cost, delays, q, propagation, out_gb, in_gb,
             rate, carbon, energy, units, *, threads=1, time_limit=600., mip_gap=0.,
             audit_path=None, reference_placements=None, reference_objective=None):
    started = perf_counter()
    K, C, R, H = source.shape
    if not units or rate <= 0 or not np.isfinite(source).all() or np.any(source < 0):
        raise ValueError('Invalid shared source/profile/rate input.')
    rebuilt = np.zeros_like(source)
    keys = set()
    for unit in units:
        hours, amounts = np.asarray(unit['hours']), np.asarray(unit['load'])
        if unit['key'] in keys or amounts.shape != (R, len(hours)) or len(hours) < 1:
            raise ValueError('Duplicate or malformed profile.')
        keys.add(unit['key'])
        if not np.array_equal(hours, np.arange(hours[0], hours[-1]+1)):
            raise ValueError('B2 requires contiguous observed hourly profiles.')
        if hours[0] < 0 or hours[-1] >= H or not np.isfinite(amounts).all() or np.any(amounts < 0):
            raise ValueError('Invalid profile hours/resources.')
        if np.any(amounts[1] <= 0):
            raise ValueError('Prepared profiles must retain positive observed GPU demand.')
        rebuilt[unit['type_id'], unit['origin']][:, hours] += amounts
    np.testing.assert_allclose(rebuilt, source, rtol=1e-12, atol=1e-8)
    resource_rows, port_rows = C*R*H, C*H
    rhs = np.concatenate((capacity.ravel(), out_gb.ravel(), in_gb.ravel()))
    if not np.isfinite(rhs).all() or np.any(rhs < 0):
        raise ValueError('Physical resource and port budgets must be finite and nonnegative.')
    row_chunks, col_chunks, value_chunks = [], [], []
    objective, owners, destinations, offsets = [], [], [], []
    local_columns = []
    n = 0
    for uindex, unit in enumerate(units):
        origin, kind = unit['origin'], unit['type_id']
        hours, amounts = np.asarray(unit['hours']), unit['load']
        before = n
        for destination in np.flatnonzero(allowed[origin]):
            net_rows, net_values, lag = _network_rows(unit, int(destination), H,
                resource_rows, port_rows, q, rate, propagation)
            # Sum repeated reservations before checking each column alone.
            if len(net_rows):
                unique, inverse = np.unique(net_rows, return_inverse=True)
                net_values = np.bincount(inverse, weights=net_values)
                net_rows = unique
                if np.any(net_values > rhs[net_rows] + 1e-10*np.maximum(rhs[net_rows], 1.)):
                    continue
            shifts = np.arange(int(delays[kind])+1)
            shifts = shifts[(shifts >= lag-1e-12) & (hours[-1]+shifts < H)]
            if not len(shifts):
                continue
            execution = hours[None, :] + shifts[:, None]
            limits = capacity[int(destination)][:, execution].transpose(1, 0, 2)
            valid = np.all(amounts[None, :, :] <= limits + 1e-10*np.maximum(limits, 1.), axis=(1, 2))
            shifts, execution = shifts[valid], execution[valid]
            m = len(shifts)
            if not m:
                continue
            columns = np.arange(n, n+m)
            res_rows = (int(destination)*R + np.arange(R)[None, :, None])*H + execution[:, None, :]
            nonzero = np.broadcast_to(amounts > 0, res_rows.shape)
            row_chunks.append(res_rows[nonzero])
            col_chunks.append(np.broadcast_to(columns[:, None, None], res_rows.shape)[nonzero])
            value_chunks.append(np.broadcast_to(amounts, res_rows.shape)[nonzero])
            if len(net_rows):
                row_chunks.append(np.tile(net_rows, m))
                col_chunks.append(np.repeat(columns, len(net_rows)))
                value_chunks.append(np.tile(net_values, m))
            values = np.sum(cost[int(destination)][:, execution].transpose(1, 0, 2)*amounts, axis=(1, 2))
            if destination != origin:
                values += float(np.sum(q[kind]*amounts[1]*carbon[origin, destination, hours]))
            objective.extend(values)
            owners.extend([uindex]*m)
            destinations.extend([int(destination)]*m)
            offsets.extend(shifts.tolist())
            if destination == origin and np.any(shifts == 0):
                local_columns.append(int(columns[np.flatnonzero(shifts == 0)[0]]))
            n += m
        if before == n:
            raise ValueError(f'No feasible whole-profile placement for {unit["key"]}; no profile dropped.')
        if (uindex+1) % 250 == 0 or uindex+1 == len(units):
            print(f'[B2] building {uindex+1}/{len(units)} profiles; {n:,} integer choices', flush=True)
    physical = sparse.coo_matrix((np.concatenate(value_chunks),
        (np.concatenate(row_chunks), np.concatenate(col_chunks))), shape=(len(rhs), n)).tocsc()
    del row_chunks, col_chunks, value_chunks
    owners, destinations, offsets = map(np.asarray, (owners, destinations, offsets))
    objective = np.asarray(objective)
    equality = sparse.csc_matrix((np.ones(n), (owners, np.arange(n))), shape=(len(units), n))
    row_scale = np.maximum(rhs, np.asarray(abs(physical).max(axis=1).toarray()).ravel())
    row_scale[row_scale == 0] = 1.
    normalized = sparse.diags(1./row_scale) @ physical
    normalized_rhs = rhs / row_scale
    scaled, scaled_rhs, multiplier = retain_small_coefficients(normalized, normalized_rhs)

    def check(point):
        return max(float(np.max(abs(equality @ point - 1), initial=0.)),
                   float(np.max(normalized @ point - normalized_rhs, initial=0.)))

    local = np.zeros(n); local[local_columns] = 1
    witness_error = check(local)
    if len(local_columns) != len(units) or witness_error > 1e-8:
        raise RuntimeError('B2 original all-local schedule failed; no solve attempted.')
    info = dict(method='B2', variables=n, integer_choices=n, equality_rows=len(units),
        inequality_rows=len(rhs), all_local_witness_error=witness_error,
        maximum_physical_row_multiplier=multiplier, time_limit_seconds=time_limit,
        requested_mip_gap=mip_gap, threads=threads, selected_profiles=len(units),
        execution_rule='same destination and integer offset; full observed hours; no inserted interruptions',
        resource_rule='each profile retains its own resource vector; aggregate ratio links removed',
        source_workload_conserved=True, builds_from_same_prepared_input=True)
    if reference_placements is not None:
        reference = {r['profile']: (int(r['destination']), int(r['shift_hours'])) for r in reference_placements}
        if set(reference) != keys or len(reference_placements) != len(units):
            raise ValueError('Old B placements and shared input have different profile identities.')
        reference_point = np.zeros(n)
        boundaries = np.searchsorted(owners, np.arange(len(units)+1))
        for uindex, unit in enumerate(units):
            dest, shift = reference[unit['key']]
            first, last = boundaries[uindex:uindex+2]
            hits = first + np.flatnonzero((destinations[first:last] == dest) & (offsets[first:last] == shift))
            if len(hits) != 1:
                raise ValueError('An old B placement is absent from B2 candidates.')
            reference_point[hits[0]] = 1
        error = check(reference_point)
        value = float(objective @ reference_point)
        if error > 1e-8:
            raise RuntimeError('Old B is not feasible under B2 physical constraints.')
        if reference_objective is not None and not np.isclose(value, reference_objective, rtol=1e-8, atol=1e-7):
            raise RuntimeError('Recomputed old B objective differs: resource/network accounting changed.')
        info.update(reference_B_feasible=True, reference_B_constraint_error=error,
                    reference_B_recomputed_objective_tco2=value)
    info['build_seconds'] = perf_counter()-started
    if audit_path:
        write_json(audit_path, info)
    print(f'[B2] solving {n:,} binary placements, {len(units):,} assignment rows; '
          f'time limit={time_limit:g}s, requested gap={mip_gap:g}, threads={threads}', flush=True)
    solve_start = perf_counter()
    objective_scale = max(float(np.max(abs(objective), initial=0.)), 1e-15)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*')
        answer = milp(objective/objective_scale, integrality=np.ones(n, int), bounds=Bounds(0., 1.),
            constraints=[LinearConstraint(equality, np.ones(len(units)), np.ones(len(units))),
                         LinearConstraint(scaled, -np.inf, scaled_rhs)],
            options=dict(time_limit=time_limit, mip_rel_gap=mip_gap, threads=threads,
                         mip_feasibility_tolerance=1e-9))
    gap = getattr(answer, 'mip_gap', None)
    certified = bool(answer.status == 0 and gap is not None and gap <= 1e-9)
    info.update(status=int(answer.status), message=str(answer.message),
        solve_seconds=perf_counter()-solve_start, optimization_certified=certified,
        solver_success=bool(answer.status == 0))
    for key in ('mip_gap', 'mip_node_count', 'mip_dual_bound'):
        value = getattr(answer, key, None)
        if value is not None and np.isfinite(value):
            info[key] = float(value)*(objective_scale if key == 'mip_dual_bound' else 1.)
    if audit_path:
        write_json(audit_path, info)
    if answer.x is None or not np.isfinite(answer.x).all():
        raise RuntimeError('B2 has no usable feasible solution: ' + answer.message)
    point = np.rint(answer.x)
    if np.max(abs(point-answer.x), initial=0.) > 1e-6 or check(point) > 1e-8:
        raise RuntimeError('B2 solution failed independent integer/physical checks.')
    selected = np.flatnonzero(point > .5)
    if len(selected) != len(units) or not np.array_equal(owners[selected], np.arange(len(units))):
        raise RuntimeError('B2 did not choose exactly one placement per profile.')
    choices = [(int(destinations[i]), int(offsets[i])) for i in selected]
    result = decode_choices(source, units, choices, q, propagation, rate, carbon, energy)
    physical_audit = audit(result, source, capacity, out_gb, in_gb, capacity)
    value = float(objective @ point)
    evaluated = float(np.sum(result['load']*cost[None])) + result['transmission_carbon_tco2']
    if not np.isclose(value, evaluated, rtol=1e-9, atol=1e-7):
        raise RuntimeError('B2 objective differs from decoded DC/WAN accounting.')
    if certified and 'reference_B_recomputed_objective_tco2' in info:
        old = info['reference_B_recomputed_objective_tco2']
        if value > old + 1e-7*max(1., abs(old)):
            raise RuntimeError('Certified B2 objective is worse than a verified feasible old B schedule.')
    info.update(objective=value, physical_audit=physical_audit,
        independent_assignment_check=True, full_hour_start_error_h=0.,
        transmission_energy_kwh=result['transmission_energy_kwh'],
        transmission_carbon_tco2=result['transmission_carbon_tco2'],
        aggregate_resource_fraction_max_spread=result['aggregate_resource_fraction_max_spread'],
        elapsed_seconds=perf_counter()-started)
    result['info'] = info
    if audit_path:
        write_json(audit_path, info)
    return result
