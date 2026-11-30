"""Optional, deterministic source allocation; original scheduling remains unchanged.

Aggregate the existing UTC-aligned input, then allocate its hourly totals by
capacity share times source-country local activity (08:00 <= hour < 20:00: 1;
otherwise: 0.3). This is a synthetic demand scenario, not observed country data.
Capacity-bounded proportional allocation preserves the hourly workload and the
original physical capacities. Scheduling and carbon accounting remain unchanged.
"""
import csv
import json
from pathlib import Path

import numpy as np

from timezone_workload import TimezoneContext, array_hash


DAY_START = 8
DAY_END = 20
DAY_FACTOR = 1.0
NIGHT_FACTOR = 0.3
PROTOCOL = 'utc_total_capacity_bounded_local_activity_08_20_1_03_v2'
RELATIVE_CAPACITY_TOLERANCE = 1e-9  # Same full-capacity guard as the existing network kernel.


def activity_shares(capacity_weights, offsets, utc_hours):
    """Return shares[c,h], activity[c,h], local_hour[c,h].

Use the local time at the START of each UTC hour, including fractional offsets.
For example, UTC 02:00 + 5.5 = local 07:30, which uses the night factor.
The arrays stay on the original UTC timeline; no second shift is performed.
"""
    weights = np.asarray(capacity_weights, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    utc_hours = np.asarray(utc_hours, dtype=np.float64)
    if (weights.ndim != 1 or offsets.shape != weights.shape or utc_hours.ndim != 1
            or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0
            or not np.isfinite(offsets).all() or not np.isfinite(utc_hours).all()):
        raise ValueError('Invalid activity-allocation inputs')
    local_hour = (utc_hours[None, :] + offsets[:, None]) % 24
    activity = np.where((local_hour >= DAY_START) & (local_hour < DAY_END),
                        DAY_FACTOR, NIGHT_FACTOR)
    scores = weights[:, None] * activity
    return scores / scores.sum(axis=0, keepdims=True), activity, local_hour


def reallocate(country_type_load, training_load, offline_load, shares):
    """Preserve every UTC-hour/type/resource total, with a shared resource-vector share."""
    arrays = [np.asarray(x, dtype=np.float64) for x in
              (country_type_load, training_load, offline_load)]
    types, training, offline = arrays
    if (types.ndim != 4 or training.shape != types.shape[1:] or offline.shape != training.shape
            or shares.shape != (types.shape[1], types.shape[-1])):
        raise ValueError('Inconsistent country/type/resource/hour shapes')
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in arrays):
        raise ValueError('Invalid source workload')
    if (not np.isfinite(shares).all() or np.any(shares < 0)
            or not np.allclose(shares.sum(axis=0), 1., rtol=0, atol=1e-12)):
        raise ValueError('Origin shares must sum to one at every hour')
    mapped = (types.sum(axis=1)[:, None, :, :] * shares[None, :, None, :],
              training.sum(axis=0)[None, :, :] * shares[:, None, :],
              offline.sum(axis=0)[None, :, :] * shares[:, None, :])
    errors = []
    for before, after, axis in zip(arrays, mapped, (1, 0, 0)):
        total = before.sum(axis=axis)
        error = np.abs(after.sum(axis=axis) - total) / np.maximum(1., np.abs(total))
        errors.append(float(error.max(initial=0)))
    if max(errors) > 1e-12:
        raise ValueError('Day/night allocation changed hourly resource-work totals')
    return mapped, errors


def capacity_bounded_shares(requested, global_resource_load, capacity):
    """Allocate the SAME hourly resource vector, with p[c,t] <= min_r(C[c,r]/G[r,t]).

    Countries at their bound keep that share; distribute the remainder among
    other countries in proportion to the requested activity weights. Equivalently
    p[c,t] = min(upper[c,t], lambda[t] * requested[c,t]), with sum_c p[c,t] = 1.
    No work is discarded, shifted in time, or independently split by resource.
    """
    requested = np.asarray(requested, dtype=np.float64)
    total = np.asarray(global_resource_load, dtype=np.float64)
    capacity = np.asarray(capacity, dtype=np.float64)
    if (requested.ndim != 2 or total.ndim != 2 or capacity.ndim != 2
            or requested.shape != (capacity.shape[0], total.shape[1])
            or capacity.shape[1] != total.shape[0]
            or any(not np.isfinite(x).all() or np.any(x < 0) for x in (requested, total, capacity))
            or not np.allclose(requested.sum(axis=0), 1., rtol=0, atol=1e-12)):
        raise ValueError('Invalid capacity-bounded allocation inputs')
    ratios = np.full((capacity.shape[0], *total.shape), np.inf)
    np.divide(capacity[:, :, None], total[None, :, :], out=ratios, where=total[None, :, :] > 0)
    upper = np.minimum(1., ratios.min(axis=1))
    supported = requested > 0
    feasible_sum = np.where(supported, upper, 0.).sum(axis=0)
    if np.any(feasible_sum < 1. - 1e-12):
        hour = int(np.argmin(feasible_sum))
        raise ValueError(f'No capacity-feasible common-resource allocation at UTC hour {hour}; '
                         f'available share={feasible_sum[hour]:.12g}. No work was removed or capacity increased.')
    # A minute numerical guard only where true aggregate slack exists. This avoids
    # putting large memory-unit rows a few ulps above the physical limit.
    guard = np.minimum(1e-12, np.maximum(feasible_sum - 1., 0.) / np.maximum(4 * feasible_sum, 1.))
    safe_upper = upper * (1. - guard[None, :])
    result = np.zeros_like(requested)
    active = supported.copy()
    for _ in range(requested.shape[0] + 1):
        scores = np.where(active, requested, 0.)
        remaining = np.maximum(1. - result.sum(axis=0), 0.)
        denominator = scores.sum(axis=0)
        proposal = scores * np.divide(remaining, denominator, out=np.zeros_like(remaining),
                                     where=denominator > 0)[None, :]
        hit = active & (proposal > safe_upper)
        settled = ~hit.any(axis=0)
        result[:, settled] += proposal[:, settled]
        active[:, settled] = False
        if not hit.any():
            break
        result[hit] = safe_upper[hit]
        active[hit] = False
    if (not np.isfinite(result).all() or np.any(result < 0)
            or np.max(np.abs(result.sum(axis=0) - 1.)) > 1e-12
            or np.max(result - upper) > 1e-12):
        raise ValueError('Capacity-bounded allocation failed its conservation/capacity check')
    # Preserve the exact requested numbers for already feasible hours.
    unchanged = np.all(requested <= safe_upper, axis=0)
    result[:, unchanged] = requested[:, unchanged]
    return result, upper


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DayNightContext(TimezoneContext):
    allocation_mode = 'daynight'

    def __init__(self, config_path, mode, output, *, capacity_weights, max_resource_utilization):
        super().__init__(config_path, mode, output)
        if not self.enabled:
            raise ValueError('Day/night allocation requires the original capital-standard mapping')
        self.capacity_weights = dict(capacity_weights)
        self.max_resource_utilization = float(max_resource_utilization)

    def transform(self, country_type_load, training_load, offline_load, **kwargs):
        # Reuse the original annual scaling, timezone interpolation, and timezone audits.
        original = super().transform(country_type_load, training_load, offline_load, **kwargs)
        countries, resources, task_types = kwargs['countries'], kwargs['resources'], kwargs['task_types']
        timestamps = kwargs['timestamps']
        weights = np.array([self.capacity_weights[c] for c in countries], dtype=np.float64)
        weights /= weights.sum()
        # The original model uses hourly UTC timestamps. Do not use destination/execution time.
        utc_hours = np.array([t.hour + t.minute / 60 for t in timestamps], dtype=np.float64)
        requested_shares, activity, local_hour = activity_shares(weights, self.offsets(countries), utc_hours)
        training_id = list(task_types).index('training')
        inference_id = list(task_types).index('inference')
        before_total = original[0].sum(axis=0) - original[0][training_id] + original[1]
        capacity = np.asarray(kwargs['resource_capacities']) * self.max_resource_utilization
        global_resource_load = before_total.sum(axis=0)
        shares, upper = capacity_bounded_shares(requested_shares, global_resource_load, capacity)
        result, errors = reallocate(*original, shares)
        if np.min(result[0][inference_id] - result[2]) < -1e-3:
            raise ValueError('Offline-inference subset exceeds combined inference after allocation')
        after_total = result[0].sum(axis=0) - result[0][training_id] + result[1]
        requested_total = requested_shares[:, None, :] * global_resource_load[None, :, :]
        requested_excess = np.maximum(requested_total - capacity[:, :, None], 0.)
        fixed = after_total - result[1] - result[2]
        excess = np.maximum(after_total - capacity[:, :, None], 0.)
        fixed_excess = np.maximum(fixed - capacity[:, :, None], 0.)
        relative_excess = excess / np.maximum(capacity[:, :, None], 1.)
        fixed_relative_excess = fixed_excess / np.maximum(capacity[:, :, None], 1.)
        if float(relative_excess.max(initial=0)) > 1e-12:
            raise ValueError('Capacity-bounded input exceeds physical capacity after reconstruction')
        adjustment = .5 * np.abs(shares - requested_shares).sum(axis=0)
        requested_contrast = .5 * np.abs(requested_shares - weights[:, None]).sum(axis=0)
        realized_contrast = .5 * np.abs(shares - weights[:, None]).sum(axis=0)
        stamp = f'{kwargs["scenario"].lower().replace(" ", "_").replace("-", "_")}_{kwargs["year"]}'
        rows = []
        for label, names, before, after in (
            ('all_task_types', task_types, original[0], result[0]),
            ('training_origin', ['training'], original[1][None], result[1][None]),
            ('offline_subset', ['offline_inference'], original[2][None], result[2][None]),
        ):
            for k, name in enumerate(names):
                for c, country in enumerate(countries):
                    for r, resource in enumerate(resources):
                        rows.append(dict(input_group=label, task_type=name, country=country, resource=resource,
                            original_work=float(before[k, c, r].sum()),
                            daynight_work=float(after[k, c, r].sum())))
        write_csv(self.output / f'DayNight_Country_Work_{stamp}.csv', rows)
        capacity_rows = []
        for c, country in enumerate(countries):
            for r, resource in enumerate(resources):
                capacity_rows.append(dict(country=country, resource=resource,
                    capacity=float(capacity[c, r]), original_peak_load=float(before_total[c, r].max()),
                    requested_daynight_peak_load=float(requested_total[c, r].max()),
                    daynight_peak_load=float(after_total[c, r].max()),
                    requested_overload_hours=int(np.count_nonzero(requested_excess[c, r] > 1e-3)),
                    total_overload_hours=int(np.count_nonzero(excess[c, r] > 1e-3)),
                    total_excess_resource_hours=float(excess[c, r].sum()),
                    fixed_overload_hours=int(np.count_nonzero(fixed_excess[c, r] > 1e-3)),
                    fixed_excess_resource_hours=float(fixed_excess[c, r].sum())))
        write_csv(self.output / f'DayNight_Capacity_Diagnostics_{stamp}.csv', capacity_rows)
        gpu = list(resources).index('gpu')
        diurnal_rows = []
        for c, country in enumerate(countries):
            for hour in range(24):
                selected = np.floor(local_hour[c]).astype(int) == hour
                if not selected.any():
                    continue
                diurnal_rows.append(dict(country=country, local_hour=hour,
                    samples=int(selected.sum()), activity_factor=float(activity[c, selected][0]),
                    mean_requested_origin_share=float(requested_shares[c, selected].mean()),
                    mean_origin_share=float(shares[c, selected].mean()),
                    original_mean_gpu_load=float(before_total[c, gpu, selected].mean()),
                    daynight_mean_gpu_load=float(after_total[c, gpu, selected].mean())))
        write_csv(self.output / f'DayNight_Local_Hour_Profile_{stamp}.csv', diurnal_rows)
        # Compact diagnostic inputs, not another raw-data cache. Preserve failed-run evidence too.
        np.savez_compressed(self.output / f'DayNight_Input_Audit_{stamp}.npz',
            countries=np.array(countries), resources=np.array(resources), task_types=np.array(task_types),
            utc_hour_index=np.arange(len(timestamps)), capacity_weights=weights,
            activity=activity, requested_origin_shares=requested_shares, origin_shares=shares,
            maximum_feasible_origin_shares=upper, reallocated_fraction_by_hour=adjustment,
            original_total_load=before_total, requested_daynight_total_load=requested_total,
            daynight_total_load=after_total, daynight_fixed_load=fixed,
            global_type_load=original[0].sum(axis=1), global_training_load=original[1].sum(axis=0),
            global_offline_load=original[2].sum(axis=0), resource_capacities=kwargs['resource_capacities'])
        metadata = dict(protocol=PROTOCOL, workload_allocation='daynight',
            scenario=kwargs['scenario'], year=int(kwargs['year']), evaluated_hours=len(timestamps),
            source_profile_hours=int(kwargs['source_hours']),
            day_start=DAY_START, day_end_exclusive=DAY_END, day_factor=DAY_FACTOR, night_factor=NIGHT_FACTOR,
            local_time_rule='UTC_hour_start_plus_original_capital_standard_offset_no_DST',
            scope='source_country_at_release_not_execution_country_or_execution_time',
            requested_formula='q[c,t]=capacity_weight[c]*activity[c,t]/sum_j(capacity_weight[j]*activity[j,t])',
            realized_formula='p[c,t]=min(min_r(capacity[c,r]/global_load[r,t]), lambda[t]*q[c,t]); sum_c p[c,t]=1',
            allocation_basis='sum_of_original_UTC_aligned_countries_for_each_hour_type_resource',
            max_hourly_conservation_errors=errors,
            original_input_sha256=[array_hash(x) for x in original],
            daynight_input_sha256=[array_hash(x) for x in result],
            original_baseline_load_sha256=array_hash(before_total),
            daynight_baseline_load_sha256=array_hash(after_total),
            carbon_sha256=array_hash(kwargs['carbon']), pue_sha256=array_hash(kwargs['pue']),
            resource_capacity_sha256=array_hash(kwargs['resource_capacities']),
            additional_capacity_clipping=False, additional_redistribution=True,
            redistribution_rule='capacity_bounded_proportional_origin_allocation_before_any_scheduling',
            numerical_capacity_guard_max_fraction=1e-12,
            additional_workload_rescaling=False, calibration_factors_unchanged=True,
            country_annual_work_preserved=False, hourly_system_work_preserved=True,
            total_overload_country_hours=int(np.count_nonzero(np.any(excess > 1e-3, axis=1))),
            fixed_overload_country_hours=int(np.count_nonzero(np.any(fixed_excess > 1e-3, axis=1))),
            max_total_capacity_excess_fraction=float(relative_excess.max(initial=0)),
            max_fixed_capacity_excess_fraction=float(fixed_relative_excess.max(initial=0)),
            requested_overload_country_hours=int(np.count_nonzero(np.any(requested_excess > 1e-3, axis=1))),
            capacity_adjusted_hours=int(np.count_nonzero(adjustment > 1e-10)),
            mean_reallocated_fraction=float(adjustment.mean()),
            gpu_work_weighted_reallocated_fraction=float(np.dot(adjustment, global_resource_load[gpu]) /
                global_resource_load[gpu].sum()) if global_resource_load[gpu].sum() > 0 else 0.,
            requested_mean_distance_from_capacity_weights=float(requested_contrast.mean()),
            realized_mean_distance_from_capacity_weights=float(realized_contrast.mean()),
            retained_activity_contrast_fraction=float(realized_contrast.sum() / requested_contrast.sum())
                if requested_contrast.sum() > 0 else None,
            failure_policy='original_terminal_local_fallback_retained; no_added_solver_fallback',
            tm_solver_scaling='equivalent_row_and_objective_scaling_only_in_daynight_branch',
            tm_rolling_relative_capacity_tolerance=RELATIVE_CAPACITY_TOLERANCE,
            tm_rolling_check_scope='daynight_only_before_and_after_every_window_no_change_to_LP_constraints',
            li_energy_policy='evaluate_this_scenario_with_original_model_no_energy_recalibration',
            trace_seam_policy='union_of_all_contributing_country_template_seams',
            interpretation='synthetic_alternative_origin_allocation_not_measured_national_demand')
        (self.output / f'DayNight_Allocation_{stamp}.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'[daynight] {kwargs["scenario"]} {kwargs["year"]}: local 08:00-20:00=1, otherwise=0.3; '
              f'hourly conservation error={max(errors):.3g}; '
              f'overload country-hours total={metadata["total_overload_country_hours"]}, '
              f'fixed={metadata["fixed_overload_country_hours"]}. '
              f'Capacity-adjusted hours={metadata["capacity_adjusted_hours"]}; '
              f'mean reallocated fraction={metadata["mean_reallocated_fraction"]:.3%}. '
              'All work and physical capacities retained; LP constraints unchanged.', flush=True)
        return result

    def seam_masks(self, countries, hours, trace_cycle_hours):
        # Every country's new input draws on the same pooled UTC series. Propagate its
        # artificial trace seams to ramping REPORTS; this does not affect scheduling.
        masks = super().seam_masks(countries, hours, trace_cycle_hours)
        return np.broadcast_to(masks.any(axis=0), masks.shape).copy()

    def validate_rolling_capacity(self, residual, capacity, *, method, window, phase):
        """Unit-aware verification only; do not change loads, bounds or LP coefficients.

        TM originally checks absolute resource units at the next window. At
        national scale, e.g. 0.004 memory units out of billions, this can reject
        an otherwise feasible solution. Match the existing network physical
        check and audit both original-unit and relative residuals at every window.
        """
        excess = np.maximum(-np.asarray(residual), 0.)
        relative = excess / np.maximum(capacity, 1.)
        absolute_max = float(excess.max(initial=0))
        relative_max = float(relative.max(initial=0))
        accepted = bool(np.isfinite(residual).all() and relative_max <= RELATIVE_CAPACITY_TOLERANCE)
        path = Path(self.output) / 'DayNight_Rolling_Capacity_Audit.csv'
        row = dict(method=method, window=window, phase=phase,
                   max_absolute_capacity_excess=absolute_max, max_relative_capacity_excess=relative_max,
                   relative_tolerance=RELATIVE_CAPACITY_TOLERANCE, accepted=accepted)
        exists = path.exists()
        with path.open('a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        if not accepted:
            raise ValueError(f'Day/night rolling capacity check failed: {method} window {window} '
                             f'{phase}: absolute={absolute_max:.12g}, relative={relative_max:.12g}')

    @staticmethod
    def correct_training_origin_records(records, baseline_training_load, resources):
        """Time-varying shares require actual per-resource annual origin sums in reports."""
        work = baseline_training_load.sum(axis=2)
        gpu = list(resources).index('gpu')
        total_gpu = work[:, gpu].sum()
        for c, record in enumerate(records):
            record['origin_training_share'] = float(work[c, gpu] / total_gpu) if total_gpu > 0 else 0.
            for r, resource in enumerate(resources):
                record[f'origin_{resource}_hours'] = float(work[c, r])

