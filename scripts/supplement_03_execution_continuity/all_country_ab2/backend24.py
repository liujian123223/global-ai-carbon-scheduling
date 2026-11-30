"""All original 24 countries: unchanged aggregate A versus independent B2.

Reuse the existing mixed-week preparation and original A kernel. Never call
the old B solver, and never require an old B completion file.
"""
import contextlib
import hashlib
import json
from pathlib import Path
import pickle
import sys
import traceback
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'independent_b2'), str(ROOT / 'mixed_workload')]
import backend as original
from b2_backend import verify_original
from b2_solver import solve_b2
from bound_solver import audit
from common import digest, lock, read_json, write_json

POLICIES = tuple(original.POLICIES)
ARMS = ('A', 'B2')


def countries24():
    from project_adapter import load_runner
    countries = list(load_runner().opt.DEFAULT_COUNTRIES)
    if len(countries) != 24 or len(set(countries)) != 24:
        raise ValueError('Bundled manuscript model does not define exactly 24 unique countries.')
    return countries


def short_name(a):
    return (f'train{a.training_profiles}_offline{a.offline_profiles}_c24_seed{a.seed}'
            f'_t{a.b_time_limit:g}_gap{a.mip_gap:g}_threads{a.solver_threads}')


def extension_hashes():
    files = list(Path(__file__).parent.glob('*.py'))
    files += [ROOT / 'independent_b2' / name for name in ('b2_solver.py', 'b2_backend.py')]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def prepare(a):
    import numpy as np
    import pandas as pd
    a.countries = countries24()
    if a.out.resolve() == a.cache_root.resolve() or a.cache_root.resolve() in a.out.resolve().parents:
        raise ValueError('New result output must be separate from the reusable week cache.')
    expected_batch = a.out / short_name(a)
    marker = expected_batch / 'ab2_24_prepared.json'
    if marker.exists() and read_json(marker)['extension'] != extension_hashes():
        raise ValueError('24-country implementation changed. Choose a new --out; previous results retained.')
    # Only shorten the directory name: the existing preparation algorithm is unmodified.
    # Writing 24 country names into one path component would exceed common limits.
    saved_name = original.job_name
    original.job_name = short_name
    try:
        batch = original.prepare_batch(a)
    finally:
        original.job_name = saved_name
    if batch != expected_batch:
        raise RuntimeError('Unexpected preparation output directory.')
    if marker.exists():
        load(batch)
        print(f'[24-country] Reusing ready shared input: {batch}', flush=True)
        return batch
    bundle, _ = original.load_bundle(batch)
    s = bundle['settings']
    if s['countries'] != bundle['meta']['countries'] or s['countries'] != countries24():
        raise ValueError('Expected all 24 original countries in original order.')
    if bundle['source'].shape[1] != 24:
        raise ValueError('Prepared source country count is not 24.')
    directions = {g: int(mask.sum()-np.trace(mask)) for g, mask in bundle['masks'].items()}
    if directions != {'GT': 552, 'ETZ': 306, 'EOR': 90}:
        raise ValueError(f'Original governance directions differ: {directions}')
    # Correct metadata inherited from the original A/B preparation. Numeric arrays
    # and sampled profiles remain byte-for-byte equivalent as numpy values.
    s.pop('strict_subset', None)
    s.update(experiment='24 countries, original A versus independent-profile B2',
        arms=list(ARMS), country_count=24, old_B_required=False,
        comparison_relation='No nested feasible-set relation asserted between A and B2',
        B2_resource_rule='each profile retains its own vector; no cross-profile aggregate-ratio links',
        cross_country_directions=directions)
    temp = batch / 'shared/inputs.tmp.pkl'
    with temp.open('wb') as stream:
        pickle.dump(bundle, stream, protocol=4)
    temp.replace(batch / 'shared/inputs.pkl')
    ready = read_json(batch / 'prepared.json')
    ready['input_sha256'] = digest(batch / 'shared/inputs.pkl')
    write_json(batch / 'prepared.json', ready)
    write_json(batch / 'shared/settings.json', s)
    rows = []
    for k, kind in enumerate(s['task_types']):
        for origin, country in enumerate(s['countries']):
            units = [u for u in bundle['units'] if u['type_id'] == k and u['origin'] == origin]
            rows.append(dict(country=country, task_type=kind, selected_mapped_profiles=len(units),
                selected_original_identities=len({u['raw_identity'] for u in units}),
                selected_gpu_equivalent_hours=float(sum(u['load'][1].sum() for u in units))))
    pd.DataFrame(rows).to_csv(batch / 'shared/sample_coverage_by_country_type.csv', index=False)
    write_json(marker, dict(extension=extension_hashes(), input_sha256=ready['input_sha256'],
        original_preparation_fingerprint=ready['fingerprint'],
        settings=s, original_A_kernel=True, old_B_required=False, results_are_annual=False))
    print(f'[24-country] {s["selected_profiles_by_type"]}; '
          f'{s["hours_evaluated"]} accounting hours including complete tails.', flush=True)
    print(f'[24-country] GT/ETZ/EOR directions: {directions}; A + B2 only, six workers.', flush=True)
    if not s['both_types_validated']:
        print('[24-country] WARNING: offline sample is empty; this run cannot validate both types.', flush=True)
    return batch


def load(batch):
    marker = read_json(batch / 'ab2_24_prepared.json')
    if marker['extension'] != extension_hashes():
        raise ValueError('24-country/B2 implementation changed after preparation.')
    ready = read_json(batch / 'prepared.json')
    verify_original(ready)
    if ready['fingerprint'] != marker['original_preparation_fingerprint']:
        raise ValueError('Original preparation fingerprint changed.')
    sha = digest(batch / 'shared/inputs.pkl')
    if sha != marker['input_sha256'] or sha != ready['input_sha256']:
        raise ValueError('Shared input changed or is damaged.')
    with (batch / 'shared/inputs.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    if bundle['settings'] != marker['settings'] or read_json(batch / 'shared/settings.json') != marker['settings']:
        raise ValueError('Shared settings differ from saved evidence.')
    signature = hashlib.sha256(json.dumps(marker, sort_keys=True).encode()).hexdigest()
    return bundle, sha, signature


def solve(batch, gov, arm):
    import numpy as np
    import pandas as pd
    from network_lp import solve_network_window
    from annual_assembly import candidate_upper_bound
    bundle, sha, signature = load(batch)
    s, ctx = bundle['settings'], bundle['ctx']
    output = batch / f'2030_base_cp_{gov}' / arm
    write_json(output / 'settings.json', dict(s, governance=gov, arm=arm, input_sha256=sha))
    print(f'[{gov}/{arm}] {s["selected_profiles"]} identical profiles; 24 countries; '
          f'{s["hours_evaluated"]} hours; one complete-horizon solve.', flush=True)
    source = bundle['source']
    delays = np.asarray(s['delays_hours'])
    args = (source, bundle['masks'][gov], bundle['capacity'], bundle['cost'], delays, ctx['q'],
            bundle['propagation'], bundle['out_gb'], bundle['in_gb'])
    start = perf_counter()
    if arm == 'A':
        groups = np.column_stack(np.where(np.any(source > 1e-12, axis=2)))
        upper = candidate_upper_bound(groups, bundle['masks'][gov], delays, source.shape[-1], 'joint')
        # This is a storage guard only; no variables/constraints or objective change.
        limit = max(3000000, upper)
        print(f'[{gov}/A] original hourly LP; candidate upper bound={upper:,}; storage guard={limit:,}', flush=True)
        result = solve_network_window(*args, per_gpu_gb_per_hour=bundle['meta']['rate'],
            network_carbon_tco2_per_gb=bundle['carbon'], network_energy_kwh_per_gb=bundle['energy'],
            solver_options={'threads': s['solver_threads']}, retain_transfer_details=True,
            variable_limit=limit)
        certified = True
        result['info']['candidate_upper_bound'] = upper
        result['info']['variable_limit'] = limit
    elif arm == 'B2':
        result = solve_b2(*args, bundle['meta']['rate'], bundle['carbon'], bundle['energy'], bundle['units'],
            threads=s['solver_threads'], time_limit=s['b_time_limit'], mip_gap=s['mip_gap'],
            audit_path=output / 'audit.json')
        certified = result['info']['optimization_certified']
    else:
        raise ValueError('24-country suite runs A/B2 only.')
    info = result['info']
    info['elapsed_seconds'] = perf_counter()-start
    info['physical_audit'] = audit(result, source, bundle['capacity'], bundle['out_gb'], bundle['in_gb'], bundle['cap'])
    write_json(output / 'audit.json', info)
    result['schedule'].to_csv(output / 'schedule.csv', index=False)
    if arm == 'B2':
        pd.DataFrame(result['profile_choices']).to_csv(output / 'profile_placements.csv', index=False)
    array = bundle['fixed'].copy()
    array[bundle['ids']] += result['load'].sum(axis=0)
    evaluated = original.evaluate(bundle, array)
    original.hourly_frame(evaluated).to_csv(output / 'hourly.csv', index=False)
    dc, wan, base = float(evaluated['carbon_tco2'].sum()), float(info['transmission_carbon_tco2']), bundle['baseline_carbon']
    net = base-dc-wan
    record = dict(method=arm, optimization_certified=certified, dc_carbon_tco2=dc,
        transmission_carbon_tco2=wan, total_carbon_tco2=dc+wan, net_reduction_tco2=net,
        net_reduction_pct=100*net/base if base else None,
        net_reduction_kg_per_selected_gpu_hour=1000*net/s['selected_gpu_equivalent_hours'],
        linearized_objective_tco2=float(info['objective']), elapsed_seconds=info['elapsed_seconds'])
    write_json(output / 'result.json', record)
    code = 0 if certified else 2
    write_json(output / 'completion.json', dict(state='complete', exit_code=code,
        optimization_certified=certified, achieved_mip_gap=info.get('mip_gap'),
        input_sha256=sha, run_signature=signature))
    print(f'[{gov}/{arm}] complete; optimality certified={certified}; '
          f'elapsed={info["elapsed_seconds"]:.2f}s', flush=True)
    return code


def worker(batch, gov, arm):
    if gov not in POLICIES or arm not in ARMS:
        raise ValueError('Unknown governance/arm.')
    output = batch / f'2030_base_cp_{gov}' / arm
    output.mkdir(parents=True, exist_ok=True)
    with lock(output):
        _, sha, signature = load(batch)
        completion = output / 'completion.json'
        if completion.exists():
            done = read_json(completion)
            if done.get('state') == 'complete' and done.get('run_signature') == signature and done.get('input_sha256') == sha:
                print(f'[{gov}/{arm}] Existing completed result retained.', flush=True)
                return done['exit_code']
        with (output / 'run.log').open('a', encoding='utf-8', buffering=1) as stream:
            with contextlib.redirect_stdout(original.Tee(sys.stdout, stream)), \
                 contextlib.redirect_stderr(original.Tee(sys.stderr, stream)):
                try:
                    return solve(batch, gov, arm)
                except BaseException as exc:
                    traceback.print_exc()
                    write_json(completion, dict(state='failed', error=str(exc), exit_code=1,
                        input_sha256=sha, run_signature=signature))
                    return 1


def collect(batch):
    import pandas as pd
    bundle, sha, signature = load(batch)
    combined, summaries, failed = [], [], []
    certified = True
    for gov in POLICIES:
        case = batch / f'2030_base_cp_{gov}'
        results = {}
        for arm in ARMS:
            file = case / arm / 'completion.json'
            done = read_json(file) if file.exists() else {}
            if done.get('state') != 'complete' or done.get('input_sha256') != sha or done.get('run_signature') != signature:
                failed.append(f'{gov}/{arm}')
            else:
                results[arm] = read_json(case / arm / 'result.json')
        if len(results) != 2:
            continue
        A, B2 = results['A'], results['B2']
        # B2 is NOT a subset of the aggregate A model; no ranking is imposed.
        rows = [bundle['baseline_result'], A, B2]
        pd.DataFrame(rows).to_csv(case / 'comparison_A_B2.csv', index=False)
        combined.extend(dict(governance=gov, **r) for r in rows)
        optimal = all(r['optimization_certified'] for r in rows)
        certified = certified and optimal
        a, b2 = A['net_reduction_tco2'], B2['net_reduction_tco2']
        summaries.append(dict(governance=gov, A_net_reduction_tco2=a, B2_net_reduction_tco2=b2,
            B2_over_A_net_saving_ratio=b2/a if a > 0 else None,
            A_minus_B2_net_reduction_tco2=a-b2,
            A_elapsed_seconds=A['elapsed_seconds'], B2_elapsed_seconds=B2['elapsed_seconds'],
            all_optimization_certified=optimal,
            B2_mip_gap=read_json(case / 'B2/completion.json').get('achieved_mip_gap'),
            warning='Model comparison; no nested continuity-retention guarantee'))
    pd.DataFrame(combined).to_csv(batch / 'comparison_all_governance.csv', index=False)
    pd.DataFrame(summaries).to_csv(batch / 'AB2_summary.csv', index=False)
    both = bundle['settings']['both_types_validated']
    write_json(batch / 'completion.json', dict(all_six_completed=not failed,
        all_optimization_certified=not failed and certified, failed_or_missing=failed,
        both_types_validated=both, scope_warning=None if both else 'Training-only evidence: no selected offline profiles.',
        old_B_required=False, results_are_annual=False, input_sha256=sha))
    return 1 if failed else (0 if certified else 2)
