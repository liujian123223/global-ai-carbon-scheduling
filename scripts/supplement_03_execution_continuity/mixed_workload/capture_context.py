"""Observe the unchanged 24-country annual preprocessing, stop before solving."""
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from common import write_json


class Captured(BaseException):
    pass


def capture(project, main_cache, carbon, folder, scan_hours):
    import run_network_experiments as original
    from project_adapter import load_runner
    from timezone_workload import TimezoneContext, shift_annual
    from transmission_carbon import load_model
    runner = load_runner()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with Path(main_cache).open('rb') as f:
        cached_root = pickle.load(f)['cache_key']['workload_root']
    seen = {}
    transform, install, argv = TimezoneContext.transform, original.install_network_kernel, sys.argv

    def observe(self, all_load, training, offline, **kw):
        seen['pre'] = np.stack([training, offline]).copy()
        seen['offsets'] = np.asarray(self.offsets(kw['countries']))
        return transform(self, all_load, training, offline, **kw)

    def interceptor(runner, args, cfg, original_args):
        def boundary(**kw):
            countries = list(original_args.countries or runner.opt.DEFAULT_COUNTRIES)
            if len(countries) != 24:
                raise ValueError('Capture must retain the original 24-country normalization.')
            source = kw['source_type_country_load']
            for kind in range(2):
                np.testing.assert_allclose(shift_annual(seen['pre'][kind], seen['offsets'], 0),
                                           source[kind], rtol=1e-9, atol=1e-7)
            ids = [cfg['countries'].index(c) for c in countries]
            propagation = np.asarray(cfg['rtt_ms'])[np.ix_(ids, ids)] / 7200000.
            rates = cfg['reference_gb_per_hour_per_installed_gpu']
            rate = min(rates.values())
            q = np.array([cfg['q_rx_gb_per_gpu_eq_h'][k] for k in runner.FLEXIBLE_TASK_TYPES]) * .1
            energy, energy_meta = load_model(args.transmission_carbon_config, countries,
                simulation_year=2030, decline_rate=.11, technology_base_year=2021)
            # Preserve the original calendar, including timezone mapping and the full delay tail.
            end = min(8760, scan_hours + int(np.ceil(max(0., -seen['offsets'].min()))) + 25)
            arrays = dict(pre=seen['pre'][..., :scan_hours], offsets=seen['offsets'],
                full_load=(kw['fixed_for_optimization'] + kw['baseline_movable_type_load'].sum(axis=0))[..., :end],
                flexible=source[..., :end], capacity_limit=kw['capacity_limit'],
                resource_capacities=kw['resource_capacities'], country_it_mw=kw['country_it_mw'],
                pue=kw['pue'], ci=kw['hourly_emission_kg_per_mwh'][..., :end],
                allowed=kw['allowed_destination_mask'], propagation=propagation, q=q, energy=energy,
                out_budget=kw['resource_capacities'][:, 1] * rates['out'],
                in_budget=kw['resource_capacities'][:, 1] * rates['in'])
            np.savez_compressed(folder / 'context.npz', **arrays)
            write_json(folder / 'context.json', dict(countries=countries, resources=list(runner.opt.RESOURCES),
                hardware=asdict(kw['hardware_config']), rate=rate, year=2030, demand='Base', grid='CP',
                governance='GT', task_types=list(runner.FLEXIBLE_TASK_TYPES),
                delays=[24, 6], energy_model=energy_meta,
                annual_mapping_hours=8760, captured_hours=end, raw_trace_scan=False))
            raise Captured()
        runner._solve_flexible_migration_windowed = boundary
        return lambda: None

    args = ['--legacy-workload-cache', str(main_cache), '--workload-path', str(cached_root),
        '--network-mode', 'finite', '--transmission-carbon-mode', 'joint',
        '--carbon-reference-year', '2025', '--policy', 'CP', '--scenarios', 'Base',
        '--years', '1', '--year-start', '2030', '--constraint', 'global',
        '--delay-hours', '24', '--offline-inference-delay-hours', '6',
        '--solve-mode', 'windowed', '--commit-hours', '24', '--max-intervals', '8760',
        '--baseline-scheduling-mode', 'matched_window', '--baseline-protocol', 'common_lp',
        '--solver', 'scipy', '--execution-policy', 'capacity', '--inference-origin-fraction', '.75',
        '--other-origin-fraction', '.50', '--capacity-quantile', '.96', '--max-resource-utilization', '1',
        '--workload-timezone', 'capital-standard', '--hourly-carbon-dir', str(carbon),
        '--hourly-carbon-scope', 'direct', '--strict-hourly-carbon',
        '--azure-transmission-policy', 'global_transfer_with_safeguards',
        '--azure-transmission-dir', str(Path(project) / 'dataset/Azure'),
        '--methods', 'linear_programming', 'local_immediate_training_overflow_constrained',
        'local_time_shift_lp', 'SM', '--output-dir', str(folder / 'original_preprocessing')]
    try:
        TimezoneContext.transform = observe
        original.install_network_kernel = interceptor
        sys.argv = [original.__file__, *args]
        original.main()
    except Captured:
        print('[context] Original annual mapping captured; no annual scheduling was run.', flush=True)
    else:
        raise RuntimeError('Original preprocessing did not reach the expected solver boundary.')
    finally:
        TimezoneContext.transform, original.install_network_kernel, sys.argv = transform, install, argv
