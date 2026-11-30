"""Run the original carbon-reference experiment with a network-aware LP kernel.

Arguments not listed here are forwarded to run_scheduling_carbon_reference.py.
Reuse original data, governance and DC reporting; extend objective/reporting with WAN carbon.
"""
import _bootstrap
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from build_zip_profiles import load_profiles
from network_lp import solve_network_window
from project_adapter import load_runner
from existing_cache import load_existing_profiles
from sm_adapter import register_method, install_sm
from method_registry import SM_METHOD
from network_sm import SM_PROTOCOL
from batch_service import PROTOCOL
from failure_diagnostics import save_failure_snapshot
from network_summaries import NetworkSummary, method_metadata, save_summaries, archive_previous_summaries
from transmission_carbon import load_model, hourly_coefficients, augment_annual, PROTOCOL as CARBON_PROTOCOL


def install_network_kernel(runner, arguments, config, original_args):
    opt = runner.opt
    original_windowed = runner._solve_flexible_migration_windowed
    original_baseline = runner._solve_flexible_common_lp_baseline
    countries = list(original_args.countries or opt.DEFAULT_COUNTRIES)
    selected = [config['countries'].index(c) for c in countries]
    propagation = np.asarray(config['rtt_ms'])[np.ix_(selected, selected)] / 2 / 1000 / 3600
    q = np.asarray([config['q_rx_gb_per_gpu_eq_h'][k] for k in runner.FLEXIBLE_TASK_TYPES]) * arguments.input_factor
    if arguments.network_mode != 'finite':
        q[:] = 0
    rates = config['reference_gb_per_hour_per_installed_gpu']
    per_gpu_rate = min(rates['out'], rates['in']) * arguments.bandwidth_factor
    dt = arguments.network_step_minutes / 60
    steps = round(1 / dt)
    output = Path(original_args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    archive_previous_summaries(output)
    (output / 'network_config_used.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    audit_records, bandwidth_frames, timing_records = [], [], []
    transfer_summary_rows, country_network_rows = [], []
    carbon_records, carbon_route_rows = [], []
    carbon_enabled = getattr(arguments, 'transmission_carbon_config', None) is not None
    carbon_mode = getattr(arguments, 'transmission_carbon_mode', 'joint')
    energy_models = {}
    if carbon_enabled:
        for year in range(original_args.year_start, original_args.year_start + original_args.years):
            energy_models[year] = load_model(arguments.transmission_carbon_config, countries,
                arguments.transmission_energy_scale, arguments.transmission_distance_model,
                simulation_year=year, decline_rate=arguments.network_energy_decline_rate,
                technology_base_year=arguments.network_technology_base_year)
        carbon_metadata = dict(protocol=CARBON_PROTOCOL, objective_mode=carbon_mode,
            ci_model=arguments.transmission_ci_model,
            annual_energy_decline_rate=arguments.network_energy_decline_rate,
            technology_base_year=arguments.network_technology_base_year,
            models_by_simulation_year={str(y): meta for y, (_, meta) in energy_models.items()})
        (output / 'transmission_carbon_config_used.json').write_text(
            json.dumps(carbon_metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        for name in ('Network_Carbon_Method_Summary.csv', 'Network_Carbon_Route_Summary.csv', 'Total_Carbon_Annual_Summary.csv'):
            if (output / name).exists():
                from datetime import datetime
                (output / name).rename(output / (name + f'.previous_{datetime.now():%Y%m%d_%H%M%S_%f}'))

    def windowed(source_type_country_load, allowed_destination_mask, capacity_limit,
                 fixed_for_optimization, baseline_movable_type_load, country_it_mw,
                 resource_capacities, pue, hourly_emission_kg_per_mwh, hardware_config,
                 delay_hours_by_type, commit_hours, task_type_names=runner.FLEXIBLE_TASK_TYPES,
                 return_schedule=False, verbose=False, progress_prefix='', solver='scipy',
                 linprog_options=None, gurobi_options=None):
        method_start = perf_counter()
        first_audit = len(audit_records)
        if solver != 'scipy':
            raise ValueError('The network extension currently validates the SciPy/HiGHS solver only')
        source = np.asarray(source_type_country_load, dtype=float)
        K, C, R, H = source.shape
        if commit_hours <= 0:
            raise ValueError('commit_hours must be positive')
        S = H * steps
        gpu_id = opt.RESOURCES.index('gpu')
        metadata = method_metadata(progress_prefix, original_args, arguments.input_factor,
                                   arguments.bandwidth_factor, H)
        energy_per_gb = None
        if carbon_enabled:
            if metadata['year'] not in energy_models:
                raise ValueError(f'Cannot resolve simulation year for network energy: {progress_prefix}')
            energy_per_gb, year_metadata = energy_models[metadata['year']]
            metadata.update(network_annual_energy_decline_rate=year_metadata['annual_energy_decline_rate'],
                network_technology_base_year=year_metadata['technology_base_year'],
                network_technology_energy_factor=year_metadata['technology_energy_factor'],
                effective_reference_kwh_per_gb=year_metadata['effective_reference_kwh_per_gb'])
        carbon_coeff = (hourly_coefficients(energy_per_gb, hourly_emission_kg_per_mwh,
            q, per_gpu_rate, propagation, arguments.transmission_ci_model) if carbon_enabled else None)
        pair_totals = np.zeros((3, K, C, C))  # actual bytes, kWh, tonnes
        method_energy = method_carbon = method_dc_objective = 0.
        summary = NetworkSummary(task_type_names, countries, propagation, gpu_id)
        gpu_capacity = resource_capacities[:, gpu_id]
        budget_out = gpu_capacity * rates['out'] * arguments.bandwidth_factor
        budget_in = gpu_capacity * rates['in'] * arguments.bandwidth_factor
        bandwidth_frames.append(pd.DataFrame(dict(method=progress_prefix, country=countries,
            gpu_capacity=gpu_capacity, out_gb_per_hour=budget_out, in_gb_per_hour=budget_in,
            out_gbps=budget_out / 450, in_gbps=budget_in / 450,
            beta=arguments.bandwidth_factor, alpha=arguments.input_factor,
            guaranteed_gb_per_hour_per_gpu=per_gpu_rate)))
        scheduled = np.zeros_like(source)
        # Persist all commitments, including future execution and in-flight arrivals.
        reserved_compute = np.zeros((C, R, S))  # resource-hours in each subslot
        committed_out, committed_in = np.zeros((C, S)), np.zeros((C, S))
        future_local_reservation = baseline_movable_type_load.sum(axis=0).copy()
        schedules, total_cost, total_variables, migrations = [], 0.0, 0, np.zeros((K, C))
        windows = list(range(0, H, commit_hours))
        for window_id, begin in enumerate(windows):
            source_end = min(H, begin + commit_hours)
            end = min(H, source_end + int(np.max(delay_hours_by_type)))
            future_local_reservation[:, :, begin:source_end] = 0
            if not np.any(source[:, :, :, begin:source_end] > 1e-12):
                continue
            slot_slice = slice(begin * steps, end * steps)
            fixed = fixed_for_optimization[:, :, begin:end]
            committed = reserved_compute[:, :, slot_slice] / dt
            cap_rate = np.broadcast_to(capacity_limit, (C, R, H))[:, :, begin:end]
            available = np.repeat(cap_rate - fixed, steps, axis=2) - committed
            if np.min(available) < -1e-6 * max(float(resource_capacities.max()), 1):
                raise RuntimeError('Previously committed resource reservation exceeds capacity')
            available = np.maximum(available, 0)
            reserve = np.minimum(np.repeat(future_local_reservation[:, :, begin:end], steps, axis=2), available)
            residual = available - reserve
            base_rate = np.repeat(fixed, steps, axis=2) + committed + reserve
            # Same marginal facility-carbon function as the original model,
            # evaluated on the actual subslot base load.
            marginal_it = opt._marginal_it_mwh_per_resource_hour(
                country_it_mw=country_it_mw, fixed_resource_load=base_rate,
                resource_capacities=resource_capacities, config=hardware_config)
            costs = marginal_it * pue[:, None, None] * np.repeat(hourly_emission_kg_per_mwh[:, None, begin:end], steps, axis=2) / 1000
            local_source = source[:, :, :, begin:end].copy()
            local_source[:, :, :, source_end - begin:] = 0
            out_available = np.maximum(budget_out[:, None] * dt - committed_out[:, slot_slice], 0)
            in_available = np.maximum(budget_in[:, None] * dt - committed_in[:, slot_slice], 0)
            if verbose:
                print(f'[network] {progress_prefix}: source {begin}..{source_end - 1}, horizon through {end - 1}; {arguments.network_step_minutes} min grid', flush=True)
            network_options = dict(linprog_options or {})
            if getattr(arguments, 'network_solver_threads', None) is not None:
                network_options['threads'] = arguments.network_solver_threads
            carbon_options = (dict(network_carbon_tco2_per_gb=carbon_coeff[:, :, begin:end],
                network_energy_kwh_per_gb=energy_per_gb, include_transmission_in_objective=carbon_mode == 'joint')
                if carbon_enabled else {})
            precision_options = (dict(physical_capacity_limits=(cap_rate, budget_out[:, None], budget_in[:, None]))
                if getattr(original_args, 'workload_allocation', 'original') == 'daynight' else {})
            try:
                result = solve_network_window(local_source, allowed_destination_mask, residual, costs,
                    delay_hours_by_type, q, propagation, out_available, in_available,
                    step_minutes=arguments.network_step_minutes, mode=arguments.network_mode, gpu_id=gpu_id,
                    per_gpu_gb_per_hour=per_gpu_rate,
                    policy='joint',
                    solver_options=network_options, variable_limit=arguments.network_variable_limit,
                    lp_method=arguments.network_lp_method, retain_transfer_details=False,
                    **carbon_options, **precision_options)
                # Independent physical-capacity guard, separate from row scaling.
                # The three network methods use identical checks and tolerances.
                for key, limit, full, label in (
                    ('reserved_resource_hours', residual, cap_rate, 'compute'),
                    ('reserved_out_gb', out_available, budget_out[:, None], 'out'),
                    ('reserved_in_gb', in_available, budget_in[:, None], 'in')):
                    error = float(np.max((result[key] - limit) / np.maximum(full, 1.), initial=0.))
                    result['info'][label + '_full_capacity_excess_fraction'] = error
                    if error > 1e-9:
                        raise RuntimeError(f'Physical {label} capacity verification failed: {error:.12g}')
            except (RuntimeError, ValueError) as exc:
                # Evidence only: the same exception still marks this method as failed.
                diagnostic_path, diagnostic_error = None, None
                context = dict(method=progress_prefix, window=window_id, source_begin=begin,
                    source_end=source_end, execution_end=end, countries=countries,
                    resources=list(opt.RESOURCES), task_types=list(task_type_names),
                    alpha=arguments.input_factor, beta=arguments.bandwidth_factor)
                solver_arguments = dict(step_minutes=arguments.network_step_minutes,
                    mode=arguments.network_mode, gpu_id=gpu_id, per_gpu_gb_per_hour=per_gpu_rate,
                    policy='sm' if progress_prefix.rpartition(' ')[-1] == SM_METHOD else
                           'joint',
                    solver_options=network_options, variable_limit=arguments.network_variable_limit,
                    lp_method=arguments.network_lp_method,
                    include_transmission_in_objective=carbon_mode == 'joint')
                try:
                    diagnostic_path = save_failure_snapshot(output, context,
                        dict(source=local_source, allowed=allowed_destination_mask, capacity=residual,
                             cost=costs, delays=delay_hours_by_type, q=q, propagation_h=propagation,
                             out_gb=out_available, in_gb=in_available,
                             **{k:v for k,v in carbon_options.items() if k != 'include_transmission_in_objective'}), solver_arguments, exc,
                        dict(capacity_limit=cap_rate, fixed_load=fixed, committed_compute=committed,
                             future_local_reservation=reserve, budget_out=budget_out, budget_in=budget_in,
                             committed_out=committed_out[:, slot_slice], committed_in=committed_in[:, slot_slice]))
                    print(f'[network-diagnostics] {diagnostic_path}', flush=True)
                except Exception as diagnostic_exc:
                    diagnostic_error = str(diagnostic_exc)
                    print(f'[network-diagnostics] Could not save snapshot: {diagnostic_error}', flush=True)
                details = getattr(exc, 'diagnostics', {})
                audit_records.append(dict(method=progress_prefix, window=window_id,
                    source_begin=begin, source_end=source_end, execution_end=end,
                    status=1, message=str(exc), service_protocol=PROTOCOL,
                    diagnostic_path=str(diagnostic_path) if diagnostic_path else '',
                    diagnostic_error=diagnostic_error,
                    conservation_error=details.get('clipped_conservation_error'),
                    inequality_error=details.get('clipped_inequality_error'),
                    raw_conservation_error=details.get('raw_conservation_error'),
                    raw_inequality_error=details.get('raw_inequality_error'),
                    solver_success=details.get('solver_success'),
                    failure_policy='fail_experiment_without_method_specific_fallback'))
                timing_records.append(dict(method=progress_prefix, status='failed',
                    completed_windows=len(audit_records) - first_audit - 1,
                    scheduling_wall_seconds=perf_counter() - method_start))
                raise
            loads = result['load']
            scheduled[:, :, :, begin:end] += loads.reshape(K, C, R, end - begin, steps).sum(axis=4)
            reserved_compute[:, :, slot_slice] += result['reserved_resource_hours']
            committed_out[:, slot_slice] += result.get('reserved_out_gb', result['out_gb'])
            committed_in[:, slot_slice] += result.get('reserved_in_gb', result['in_gb'])
            summary.add_window(local_source, result)
            frame = result['schedule']
            if carbon_enabled:
                method_energy += result['info']['transmission_energy_kwh']
                method_carbon += result['info']['transmission_carbon_tco2']
                method_dc_objective += result['info']['dc_objective_tco2']
                if not frame.empty:
                    ids = tuple(frame[c].to_numpy(dtype=int) for c in
                        ('movable_type_id', 'source_country_id', 'execution_country_id'))
                    for pos, col in enumerate(('input_gb', 'transmission_energy_kwh', 'transmission_carbon_tco2')):
                        np.add.at(pair_totals[pos], ids, frame[col].to_numpy(dtype=float))
            if not frame.empty:
                frame = frame.copy()
                frame['source_hour'] += begin; frame['execution_hour'] += begin
                frame['execution_slot'] += begin * steps; frame['execution_start_h'] += begin
                for key in ('execution_end_h', 'input_complete_h'):
                    if key in frame:
                        frame[key] += begin
                for row in frame.itertuples(index=False):
                    if row.source_country_id != row.execution_country_id:
                        migrations[row.movable_type_id, row.source_country_id] += (
                            row.share * source[row.movable_type_id, row.source_country_id, gpu_id, row.source_hour])
                schedules.append(frame)
                # Detailed annual CSV retention is disabled. Keep the schedules above:
                # they still feed the original migration/energy/carbon reports.
            info = result['info']
            audit_records.append(dict(method=progress_prefix, window=window_id, source_begin=begin,
                source_end=source_end, execution_end=end, mode=arguments.network_mode,
                alpha=arguments.input_factor, beta=arguments.bandwidth_factor,
                out_capacity_violation_gb=float(np.max(committed_out[:, slot_slice] - budget_out[:, None] * dt, initial=0)),
                in_capacity_violation_gb=float(np.max(committed_in[:, slot_slice] - budget_in[:, None] * dt, initial=0)),
                **info))
            total_cost += info['objective']; total_variables += info['variables']
            # Persist evidence after each completed window, including if a later process is killed.
            pd.DataFrame(audit_records).to_csv(output / 'Network_Window_Audit.csv', index=False)
            if verbose:
                print(f'[network] completed window {window_id + 1}/{len(windows)}: '
                      f'{info["variables"]:,} variables, build={info.get("matrix_build_seconds", 0):.1f}s, '
                      f'solve={info.get("solver_seconds", 0):.1f}s', flush=True)
        frame = pd.concat(schedules, ignore_index=True) if schedules else runner._empty_flexible_schedule()
        # Preserve original hourly reporting; continuous times enter only the small summaries.
        if not frame.empty:
            keys = ['movable_type_id', 'movable_task_type', 'source_country_id', 'source_hour',
                    'execution_country_id', 'execution_hour', 'delay_hours']
            frame = frame.groupby(keys, as_index=False).share.sum()
        for task in range(K):
            np.testing.assert_allclose(scheduled[task].sum(axis=(0, 2)), source[task].sum(axis=(0, 2)), rtol=1e-7, atol=1e-5)
        if carbon_enabled:
            carbon_records.append(dict(**metadata, transmission_energy_kwh=method_energy,
                transmission_carbon_tco2=method_carbon, dc_linearized_objective_tco2=method_dc_objective,
                solver_objective_tco2=total_cost, objective_mode=carbon_mode, status='completed'))
            for k, o, j in np.argwhere(pair_totals[0] > 0):
                carbon_route_rows.append(dict(**metadata, task_type=task_type_names[k],
                    origin=countries[o], destination=countries[j], input_gb=pair_totals[0,k,o,j],
                    transmission_energy_kwh=pair_totals[1,k,o,j], transmission_carbon_tco2=pair_totals[2,k,o,j]))
        transfer_summary_rows.extend(summary.transfer_rows(metadata, source[:, :, gpu_id, :].sum(axis=(1, 2))))
        country_network_rows.extend(summary.country_rows(metadata, committed_out, committed_in, budget_out, budget_in))
        timing_records.append(dict(method=progress_prefix, status='completed',
            completed_windows=len(audit_records) - first_audit,
            scheduling_wall_seconds=perf_counter() - method_start))
        return scheduled, frame if return_schedule else runner._empty_flexible_schedule(), dict(
            status=0, message='Network-aware rolling LP completed; see Network_Window_Audit.csv for checks/fallbacks.',
            objective=total_cost, carbon_objective_tco2=total_cost, variables=total_variables, windows=len(windows),
            source_migrated_gpu_hours_by_type=migrations)

    runner._solve_flexible_migration_windowed = windowed

    def local_or_network_baseline(method_name, **kwargs):
        if method_name != runner.LOCAL_TIME_SHIFT_LP:
            return original_baseline(method_name=method_name, **kwargs)
        # Original TM resolves its windowed function through its module globals.
        previous = runner._solve_flexible_migration_windowed
        started = perf_counter()
        runner._solve_flexible_migration_windowed = original_windowed
        try:
            answer = original_baseline(method_name=method_name, **kwargs)
        finally:
            runner._solve_flexible_migration_windowed = previous
        timing_records.append(dict(method=kwargs.get('progress_prefix', method_name),
            status='completed', completed_windows=answer[2].get('windows'), scheduling_wall_seconds=perf_counter() - started,
            kernel='preserved_original_TM'))
        return answer

    runner._solve_flexible_common_lp_baseline = local_or_network_baseline

    if carbon_enabled:
        original_experiment = runner._run_flexible_workload_migration_optimization
        def experiment_with_carbon(*args, **kwargs):
            results = original_experiment(*args, **kwargs)
            annual = augment_annual(results['annual_summary'], carbon_records, carbon_mode,
                arguments.transmission_energy_scale, arguments.transmission_distance_model, arguments.transmission_ci_model,
                decline_rate=arguments.network_energy_decline_rate,
                technology_base_year=arguments.network_technology_base_year)
            results['annual_summary'] = annual
            if kwargs.get('save_outputs', True):
                paths = list(output.glob('Training_Migration_Annual_Summary_*.csv'))
                if len(paths) != 1:
                    raise RuntimeError('Expected exactly one current annual summary to augment')
                annual.to_csv(paths[0], index=False)
                annual.to_csv(output / 'Total_Carbon_Annual_Summary.csv', index=False)
                protocol_path = output / 'scheduling_protocol.json'
                protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
                protocol.update(transmission_carbon_protocol=CARBON_PROTOCOL, transmission_objective_mode=carbon_mode,
                    network_annual_energy_decline_rate=arguments.network_energy_decline_rate,
                    network_technology_base_year=arguments.network_technology_base_year,
                    common_lp_objective='DC_marginal_carbon_plus_WAN_attributed_carbon' if carbon_mode == 'joint' else 'DC_marginal_carbon_only_WAN_evaluated_posthoc',
                    annual_legacy_carbon_columns='DC_only; use optimized_total_carbon_tco2 and net_carbon_reduction_tco2')
                protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
            return results
        runner._run_flexible_workload_migration_optimization = experiment_with_carbon

    def save_audit():
        save_summaries(output, transfer_summary_rows, country_network_rows)
        if carbon_records:
            pd.DataFrame(carbon_records).to_csv(output / 'Network_Carbon_Method_Summary.csv', index=False)
        if carbon_route_rows:
            pd.DataFrame(carbon_route_rows).to_csv(output / 'Network_Carbon_Route_Summary.csv', index=False)
        if audit_records:
            pd.DataFrame(audit_records).to_csv(output / 'Network_Window_Audit.csv', index=False)
        if bandwidth_frames:
            pd.concat(bandwidth_frames, ignore_index=True).to_csv(output / 'Network_Country_Budgets.csv', index=False)
        if timing_records:
            timings = pd.DataFrame(timing_records)
            audits = pd.DataFrame(audit_records)
            columns = [c for c in ('matrix_build_seconds', 'solver_seconds', 'validation_seconds',
                'decode_seconds', 'window_total_seconds') if c in audits]
            if columns:
                timings = timings.merge(audits.groupby('method', as_index=False)[columns].sum(), on='method', how='left')
            timings['scope'] = 'scheduling kernel including rolling bookkeeping; excludes input loading and annual report generation'
            timings.to_csv(output / 'Network_Method_Timing.csv', index=False)
        # Disabled by request: Network_Hourly_Batch_Schedule.csv
        # Disabled by request: Network_Complete_Input_Transfers.csv
        # Failed-window NPZ/JSON evidence replaces these files for diagnostics.
    return save_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transmission-carbon-config', type=Path, default=_bootstrap.NETWORK_DIR / 'config/transmission_carbon.json')
    parser.add_argument('--transmission-carbon-mode', choices=['joint', 'posthoc'], default='joint')
    parser.add_argument('--transmission-energy-scale', type=float, default=1.)
    parser.add_argument('--network-energy-decline-rate', type=float, default=.11)
    parser.add_argument('--network-technology-base-year', type=int, default=2021)
    parser.add_argument('--transmission-distance-model', choices=['linear', 'constant'], default='linear')
    parser.add_argument('--transmission-ci-model', choices=['hourly', 'period_mean'], default='hourly')
    parser.add_argument('--network-config', type=Path, default=_bootstrap.NETWORK_DIR / 'config/network_config.json')
    parser.add_argument('--network-mode', choices=['finite', 'rtt_only', 'no_network'], default='finite')
    parser.add_argument('--bandwidth-factor', type=float, default=1.0)
    parser.add_argument('--input-factor', type=float, default=.1)
    parser.add_argument('--network-step-minutes', type=int, choices=[60], default=60)
    parser.add_argument('--exclude-rtt', action='store_true')
    parser.add_argument('--network-variable-limit', type=int, default=200000000)
    parser.add_argument('--network-lp-method', choices=['highs', 'highs-ds', 'highs-ipm'], default='highs')
    parser.add_argument('--network-solver-threads', type=int, help='Optional HiGHS thread count per process')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--compact-profiles', type=Path)
    inputs.add_argument('--legacy-workload-cache', type=Path)
    parser.add_argument('--allow-subset-profile', action='store_true')
    args, remaining = parser.parse_known_args()
    if not np.isfinite(args.network_energy_decline_rate) or not 0 <= args.network_energy_decline_rate < 1:
        parser.error('Network annual energy decline must be in [0, 1)')
    if args.network_technology_base_year != 2021:
        parser.error('The cited network energy baseline is for 2021')
    if args.network_solver_threads is not None and args.network_solver_threads <= 0:
        parser.error('Solver thread count must be positive')
    if args.bandwidth_factor < 0 or args.input_factor < 0 or not np.isfinite([args.bandwidth_factor, args.input_factor]).all():
        parser.error('Bandwidth/input factors must be finite and non-negative')
    config = json.loads(args.network_config.read_text(encoding='utf-8'))
    if args.exclude_rtt:
        config['rtt_ms'] = np.zeros_like(config['rtt_ms']).tolist()
    runner = load_runner()
    register_method(runner)
    sys.argv = [runner.__file__, *remaining]
    original_args = runner.parse_args()
    requested_methods = runner._resolve_protocol_methods(original_args.methods, original_args.baseline_protocol)
    allowed_methods = {'linear_programming', 'SM', 'local_time_shift_lp',
                       'local_immediate_training_overflow_constrained'}
    if set(requested_methods) != allowed_methods:
        parser.error('Annual study runs exactly JSM, SM, TM and LI')
    if not 0 < original_args.commit_hours <= original_args.max_intervals:
        parser.error('Use 0 < commit_hours <= max_intervals')
    if original_args.commit_hours != min(24, original_args.max_intervals):
        parser.error('This study requires 24h source windows (short smoke runs use their full length)')
    if original_args.hourly_carbon_scope != 'direct' or not original_args.strict_hourly_carbon:
        parser.error('This study requires strict hourly direct carbon factors')
    if args.input_factor != .1 or args.bandwidth_factor != 1. or args.exclude_rtt:
        parser.error('The primary study uses alpha=0.1, beta=1, with RTT')
    if original_args.workload_timezone != 'capital-standard' or args.network_mode != 'finite':
        parser.error('This study requires capital-standard timezones and finite transmission')
    if original_args.solve_mode != 'windowed' or original_args.baseline_protocol != 'common_lp':
        parser.error('Use original --solve-mode windowed --baseline-protocol common_lp')
    if original_args.disable_offline_inference_migration:
        parser.error('This implementation requires the joint training/offline workflow')
    profile_metadata = None
    if args.legacy_workload_cache:
        profiles, profile_metadata = load_existing_profiles(args.legacy_workload_cache, runner,
            original_args.workload_path, original_args.capacity_quantile)
        runner._prepare_workload_profiles = lambda **kwargs: profiles
    elif args.compact_profiles:
        profile_metadata = json.loads((args.compact_profiles / 'profile_metadata.json').read_text(encoding='utf-8'))
        if not np.isclose(profile_metadata['capacity_quantile'], original_args.capacity_quantile):
            parser.error('Compact profile capacity quantile differs from the requested original model setting')
        profiles = load_profiles(args.compact_profiles, runner, args.allow_subset_profile)
        runner._prepare_workload_profiles = lambda **kwargs: profiles
    output = Path(original_args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(network_config_sha256=hashlib.sha256(args.network_config.read_bytes()).hexdigest(),
                    network_mode=args.network_mode, bandwidth_factor=args.bandwidth_factor,
                    input_factor=args.input_factor, grid_minutes=args.network_step_minutes,
                    include_rtt=not args.exclude_rtt,
                    network_solver='scipy_highs', service_protocol=PROTOCOL,
                    bandwidth_service='fixed_per_gpu_guarantee_not_a_decision_variable',
                    guaranteed_gb_per_hour_per_gpu=min(config['reference_gb_per_hour_per_installed_gpu'].values()) * args.bandwidth_factor,
                    fairness_contract='same_LP_only_execution_options_differ; TM_is_local_restriction',
                    failure_policy='fail_experiment_without_method_specific_fallback',
                    diagnostic_only_patch='failure_evidence_20261106', solver_retries=0,
                    large_network_csvs_saved=False,
                    solver_threads=args.network_solver_threads,
                    sm_protocol=SM_PROTOCOL if SM_METHOD in requested_methods else None,
                    original_arguments=remaining, subset_profile_allowed=args.allow_subset_profile,
                    workload_source=profile_metadata,
                    conclusion_scope='conditional_scenario_not_real_national_network_prediction',
                    complete_assignment_input_required=True, transmission_energy_included=True,
                    transmission_carbon_protocol=CARBON_PROTOCOL,
                    transmission_objective_mode=args.transmission_carbon_mode,
                    transmission_energy_scale=args.transmission_energy_scale,
                    network_annual_energy_decline_rate=args.network_energy_decline_rate,
                    network_technology_base_year=args.network_technology_base_year,
                    transmission_distance_model=args.transmission_distance_model,
                    transmission_ci_model=args.transmission_ci_model)
    if getattr(original_args, 'workload_allocation', 'original') == 'daynight':
        manifest.update(solver_retries=1,
            solver_retry_policy='at_most_one_same_LP_IPM_retry_only_after_physical_capacity_rejection',
            physical_capacity_tolerance=1e-9, workload_and_constraints_unchanged_on_retry=True)
    manifest.update(planning_mode='single_horizon' if original_args.commit_hours >= original_args.max_intervals else 'rolling_windows',
        hours=original_args.max_intervals,
        planning_windows=int(np.ceil(original_args.max_intervals / original_args.commit_hours)),
        execution_tail_hours=24,
        commit_hours=original_args.commit_hours, shared_preprocessing=True,
        local_methods_kernel='preserved_original_TM_and_LI',
        assembly='preallocated_candidates_chunked_CSC_float64_same_coefficients')
    import platform
    from importlib.metadata import version
    manifest['environment'] = dict(python=sys.version, platform=platform.platform(),
        packages={name: version(name) for name in ('numpy', 'pandas', 'scipy', 'pyarrow')})
    manifest['code_sha256'] = {str(p.relative_to(_bootstrap.PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*Path(__file__).parent.glob('*.py'),
                  _bootstrap.PROJECT / 'core/workload_scheduling_engine.py', Path(runner.__file__)]}
    (output / 'network_run_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    save_audit = install_network_kernel(runner, args, config, original_args)
    if SM_METHOD in requested_methods:
        install_sm(runner, args, original_args, globals())
    try:
        runner.main()
    finally:
        save_audit()


if __name__ == '__main__':
    main()
