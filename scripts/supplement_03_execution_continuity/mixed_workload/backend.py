"""Joint training/offline-inference A/B validation with one common source snapshot."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import traceback
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import attach, digest, identity, lock, read_json, write_json
attach(ROOT / 'original')
from sample_inputs import TASK_TYPES, DELAYS, PREPROCESSING_VERSION

POLICIES = {
    'GT': 'global_transfer_with_safeguards',
    'ETZ': 'eea_adequacy_trusted_zone',
    'EOR': 'eea_only_regional_residency',
}
DEFAULT_COUNTRIES = ['China', 'USA', 'Canada', 'Norway', 'France']


def extension_hashes():
    return {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def policy_masks(runner, countries):
    """Use the original matrix loader, threshold and global geographic constraint."""
    import numpy as np
    masks = {}
    for label, policy in POLICIES.items():
        _, mask, _, _ = runner.opt._load_transmission_policy_matrix(
            countries=countries, policy_transmission_matrix=None,
            azure_transmission_policy=policy, azure_transmission_dir=ROOT / 'original/dataset/Azure',
            policy_block_cost=runner.opt.DEFAULT_POLICY_BLOCK_COST)
        masks[label] = runner.opt._apply_migration_constraint_to_allowed_mask(
            mask, 'global', np.array([], dtype=np.int32))
    if np.any(masks['EOR'] & ~masks['ETZ']) or np.any(masks['ETZ'] & ~masks['GT']):
        raise ValueError('Original governance matrices do not form the expected nested permissions.')
    return masks


def job_name(a):
    return (f'train{a.training_profiles}_offline{a.offline_profiles}_seed{a.seed}_' + '_'.join(a.countries)
            + f'_t{a.b_time_limit:g}_gap{a.mip_gap:g}_threads{a.solver_threads}')


def evaluate(bundle, load):
    from project_adapter import load_runner
    runner = load_runner()
    ctx, meta, H = bundle['ctx'], bundle['meta'], bundle['settings']['hours_evaluated']
    return runner.opt._evaluate_country_hourly_carbon(
        country_it_mw=ctx['country_it_mw'], country_resource_load=load,
        resource_capacities=ctx['resource_capacities'], pue=ctx['pue'],
        hourly_emission_kg_per_mwh=ctx['ci'][:, :H],
        hardware_config=runner.opt.HardwarePowerConfig(**meta['hardware']), max_resource_utilization=1.)


def prepare_batch(a):
    """Prepare once under the existing cache lock, then give six workers one snapshot."""
    import numpy as np
    import pandas as pd
    from capture_context import capture
    from sample_inputs import prepare_kind, reuse_training_cache
    from project_adapter import load_runner
    from build_zip_profiles import worker_config
    from existing_cache import load_existing_profiles
    from transmission_carbon import hourly_coefficients

    project = ROOT / 'original'
    for relative, expected in read_json(ROOT / 'original_source_manifest.json')['unchanged_files'].items():
        if digest(project / relative) != expected:
            raise ValueError(f'Original bundled file changed: {relative}')
    signature, main = identity(project, a.main_cache, a.carbon_dir, a.raw_root, 7)
    fingerprint = dict(original=signature, extension=extension_hashes(),
        parameters={k: getattr(a, k) for k in ('training_profiles', 'offline_profiles', 'countries', 'seed', 'solver_threads',
                                              'b_time_limit', 'mip_gap')})
    batch = a.out / job_name(a)
    batch.mkdir(parents=True, exist_ok=True)
    ready = batch / 'prepared.json'
    if ready.exists():
        saved = read_json(ready)
        if saved['fingerprint'] != fingerprint:
            raise ValueError('Prepared experiment inputs/code changed. Use another --out; old results retained.')
        if digest(batch / 'shared/inputs.pkl') != saved['input_sha256']:
            raise ValueError('Prepared shared input is damaged.')
        print(f'[suite] Reusing completed shared input: {batch}', flush=True)
        return batch

    a.cache_root.mkdir(parents=True, exist_ok=True)
    with lock(a.cache_root):
        manifest = a.cache_root / 'cache_identity.json'
        cache_signature = dict(original=signature, preprocessing_version=PREPROCESSING_VERSION,
                               preprocessing={name: digest(Path(__file__).parent / name)
                                              for name in ('sample_inputs.py', 'capture_context.py')})
        if manifest.exists() and read_json(manifest) != cache_signature:
            raise ValueError('Existing cache identity differs. Check --cache-root and unchanged data/code paths.')
        write_json(manifest, cache_signature)
        folder = a.cache_root / 'shared'
        folder.mkdir(exist_ok=True)
        runner = load_runner()
        with main.open('rb') as f:
            cached_root = pickle.load(f)['cache_key']['workload_root']
        profiles, _ = load_existing_profiles(main, runner, cached_root)
        raw_types = np.stack([profiles[0].load[list(runner.opt.TASK_TYPES).index('training'), :, :168],
                              profiles[1].load[list(runner.opt.TASK_TYPES).index('inference'), :, :168]])
        if not (folder / 'CONTEXT_READY.json').exists():
            capture(project, main, a.carbon_dir, folder, 168)
            write_json(folder / 'CONTEXT_READY.json', {'sha256': digest(folder / 'context.npz')})
        elif read_json(folder / 'CONTEXT_READY.json')['sha256'] != digest(folder / 'context.npz'):
            raise ValueError('Saved original context is damaged.')
        with np.load(folder / 'context.npz') as f:
            ctx = {k: f[k] for k in f.files}
        meta = read_json(folder / 'context.json')
        ids = [meta['countries'].index(c) for c in a.countries]
        np.testing.assert_array_equal(meta['delays'], DELAYS)
        if meta['task_types'] != list(TASK_TYPES):
            raise ValueError('Original flexible type order differs.')
        reuse_training_cache(a.training_cache_root, folder / 'training_week', signature, ROOT)
        units, selection = [], {}
        for kind_id, (kind, count) in enumerate(zip(TASK_TYPES, (a.training_profiles, a.offline_profiles))):
            selected, details = prepare_kind(kind, a.raw_root, folder / f'{kind}_week', worker_config(runner),
                raw_types[kind_id], ctx['pre'][kind_id, ids], ctx['offsets'][ids], count, a.seed, a.prepare_workers)
            units.extend(selected)
            selection[kind] = details
        if not any(u['type_id'] == 0 for u in units):
            raise ValueError('No eligible training profiles: no joint validation produced.')

    # Same assembly and marginal-cost calculation as the original run.py.
    H = max(int(u['hours'][-1]) + int(DELAYS[u['type_id']]) + 1 for u in units)
    if H > ctx['full_load'].shape[-1]:
        raise ValueError('Context does not cover the complete execution tail.')
    C = len(ids)
    source = np.zeros((2, C, 4, H))
    for u in units:
        source[u['type_id'], u['origin']][:, u['hours']] += u['load']
    for kind_id in range(2):
        original_type = ctx['flexible'][kind_id, ids, :, :H]
        if np.max((source[kind_id]-original_type)/np.maximum(original_type, 1.), initial=0.) > 1e-9:
            raise ValueError(f'Mapped sample exceeds original {TASK_TYPES[kind_id]} load.')
    sample = source.sum(axis=0)
    full = ctx['full_load'][..., :H].copy()
    fixed = full.copy()
    fixed[ids] -= sample
    if np.min(fixed) < -1e-7:
        raise ValueError('Negative fixed background.')
    fixed = np.maximum(fixed, 0.)
    np.testing.assert_allclose(fixed[ids]+sample, full[ids], rtol=1e-10, atol=1e-7)
    cap = np.broadcast_to(ctx['capacity_limit'], full.shape)
    if np.max((full-cap)/np.maximum(cap, 1.), initial=0.) > 1e-9:
        raise ValueError('Original background exceeds capacity; no capacity was added.')
    capacity = np.maximum(cap[ids]-fixed[ids], 0.)
    hardware = runner.opt.HardwarePowerConfig(**meta['hardware'])
    marginal = runner.opt._marginal_it_mwh_per_resource_hour(
        country_it_mw=ctx['country_it_mw'][ids], fixed_resource_load=fixed[ids],
        resource_capacities=ctx['resource_capacities'][ids], config=hardware)
    cost = marginal * ctx['pue'][ids, None, None] * ctx['ci'][ids, None, :H] / 1000.
    masks = policy_masks(runner, a.countries)
    np.testing.assert_array_equal(masks['GT'], ctx['allowed'][np.ix_(ids, ids)])
    propagation = ctx['propagation'][np.ix_(ids, ids)]
    energy = ctx['energy'][np.ix_(ids, ids)]
    carbon = hourly_coefficients(energy, ctx['ci'][ids, :H], ctx['q'], meta['rate'], propagation)
    settings = dict(requested_training_profiles=a.training_profiles, requested_offline_profiles=a.offline_profiles,
        selected_profiles=len(units), selected_profiles_by_type={k: selection[k]['selected_profiles'] for k in TASK_TYPES},
        countries=a.countries, task_types=list(TASK_TYPES), delays_hours=DELAYS.tolist(),
        seed=a.seed, year=2030, demand='Base', grid='CP', governance=list(POLICIES), days_read=7,
        hours_evaluated=H, input_mapping='full-24-country annual scaling retained; no sample rescaling',
        optimization='one common full horizon; not the main 24h rolling algorithm',
        background='all nonselected training/offline and all online/other load stays fixed locally in BOTH arms',
        profile_scope='within-week consecutive observed training and offline profiles, not proven full business jobs',
        strict_subset='B retains A resource-ratio constraints and adds same-country/offset plus full-hour execution',
        solver_threads=a.solver_threads, b_time_limit=a.b_time_limit, mip_gap=a.mip_gap,
        selected_gpu_equivalent_hours=float(sample[:, 1].sum()), selection=selection,
        both_types_validated=all(selection[k]['selected_profiles'] > 0 for k in TASK_TYPES))
    bundle = dict(ctx=ctx, meta=meta, ids=ids, full=full, fixed=fixed, cap=cap[ids],
        source=source, capacity=capacity, cost=cost, units=units, masks=masks,
        propagation=propagation, energy=energy, carbon=carbon,
        out_gb=np.broadcast_to(ctx['out_budget'][ids, None], (C, H)).copy(),
        in_gb=np.broadcast_to(ctx['in_budget'][ids, None], (C, H)).copy(), settings=settings)
    baseline = evaluate(bundle, full)
    dc = float(baseline['carbon_tco2'].sum())
    bundle['baseline_carbon'] = dc
    bundle['baseline_result'] = dict(method='LI', optimization_certified=True, dc_carbon_tco2=dc,
        transmission_carbon_tco2=0., total_carbon_tco2=dc, net_reduction_tco2=0., net_reduction_pct=0.,
        net_reduction_kg_per_selected_gpu_hour=0., linearized_objective_tco2=None, elapsed_seconds=0.)
    shared = batch / 'shared'
    shared.mkdir(exist_ok=True)
    write_json(shared / 'settings.json', settings)
    pd.DataFrame([dict(profile=u['key'], raw_identity=u['raw_identity'], task_type=u['task_type'],
        country=a.countries[u['origin']], first_hour=int(u['hours'][0]),
        last_hour=int(u['hours'][-1]), observed_hours=len(u['hours']), gpu_hours=float(u['load'][1].sum()))
        for u in units]).to_csv(shared / 'selected_profiles.csv', index=False)
    pd.DataFrame([selection[k] for k in TASK_TYPES]).to_csv(shared / 'sample_coverage_by_type.csv', index=False)
    hourly_frame(baseline).to_csv(shared / 'LI_hourly.csv', index=False)
    for governance, mask in masks.items():
        case = batch / f'2030_base_cp_{governance}'
        case.mkdir(exist_ok=True)
        pd.DataFrame(mask.astype(int), index=a.countries, columns=a.countries).to_csv(case / 'permission_matrix.csv')
        bound = sum(int(mask[u['origin']].sum())*(int(DELAYS[u['type_id']])+1) for u in units)
        print(f'[suite] {governance}: {int(mask.sum())-C} cross-country directions; '
              f'B integer candidates <= {bound:,}.', flush=True)
    temp = shared / 'inputs.tmp.pkl'
    with temp.open('wb') as f:
        pickle.dump(bundle, f, protocol=4)
    temp.replace(shared / 'inputs.pkl')
    write_json(ready, dict(fingerprint=fingerprint, input_sha256=digest(shared / 'inputs.pkl')))
    print(f'[suite] Shared input ready: {len(units)} profiles, {C} countries, {H} accounting hours.', flush=True)
    return batch


def hourly_frame(evaluated):
    import numpy as np
    import pandas as pd
    power = evaluated['facility_energy_mwh'].sum(axis=0)
    return pd.DataFrame(dict(utc_hour=np.arange(len(power)), facility_power_mw=power,
                             dc_carbon_tco2=evaluated['carbon_tco2'].sum(axis=0)))


def load_bundle(batch):
    saved = read_json(batch / 'prepared.json')
    if saved['fingerprint']['extension'] != extension_hashes():
        raise ValueError('Extension code changed after preparation.')
    for name, expected in saved['fingerprint']['original']['code'].items():
        if digest(name) != expected:
            raise ValueError(f'Original implementation changed: {name}')
    if digest(batch / 'shared/inputs.pkl') != saved['input_sha256']:
        raise ValueError('Shared input hash differs.')
    with (batch / 'shared/inputs.pkl').open('rb') as f:
        return pickle.load(f), saved['input_sha256']






class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file
    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()
        return len(text)
    def flush(self):
        self.stream.flush()
        self.file.flush()


