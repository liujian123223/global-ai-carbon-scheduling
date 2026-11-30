"""Predeclared scenarios; no empirical legal eligibility is inferred from traces."""
import math

VERSION = 'permission_eligibility_v1'
PROFILES = ('uniform_100', 'uniform_075', 'uniform_050', 'uniform_025',
            'training_favoured', 'offline_favoured')
GOVERNANCE = {'global_transfer_with_safeguards': 'global',
              'eea_adequacy_trusted_zone': 'trusted',
              'eea_only_regional_residency': 'eea_only'}


def build_cases(requested=None):
    cases = [dict(run_id=f'{profile}__2030_base_cp_{short}', year=2030,
                  scenario='Base', policy='CP', governance=governance,
                  eligibility_profile=profile, workload_allocation='original',
                  original_case_id=f'2030_base_cp_{short}')
             for profile in PROFILES for governance, short in GOVERNANCE.items()]
    if requested:
        lookup = {c['run_id']: c for c in cases}
        if len(set(requested)) != len(requested) or any(k not in lookup for k in requested):
            raise ValueError('Unknown or duplicate permission case ID')
        return [lookup[k] for k in requested]
    return cases


def eligibility_rates(profile, training_gpu_hours, offline_gpu_hours):
    values = (float(training_gpu_hours), float(offline_gpu_hours))
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Both annual workload types must have positive finite GPU work')
    total = sum(values)
    w = [v / total for v in values]
    if profile.startswith('uniform_') and profile in PROFILES:
        rho = int(profile.rsplit('_', 1)[1]) / 100.
        caps = [rho, rho]
    elif profile in ('training_favoured', 'offline_favoured'):
        delta = .25 * min(w)
        sign = 1 if profile == 'training_favoured' else -1
        caps = [.5 + sign * delta / w[0], .5 - sign * delta / w[1]]
    else:
        raise ValueError('Unknown eligibility profile: ' + profile)
    target = caps[0] if profile.startswith('uniform_') else .5
    weighted = sum(a * b for a, b in zip(w, caps))
    if not all(0 <= x <= 1 for x in caps) or not math.isclose(weighted, target, abs_tol=1e-14):
        raise RuntimeError('Eligibility budget identity failed')
    return dict(protocol=VERSION, profile=profile, type_names=['training', 'offline_inference'],
                annual_gpu_hours=list(values), annual_gpu_weights=w, rates=caps,
                annual_eligible_gpu_hours=[v * c for v, c in zip(values, caps)],
                weighted_eligible_fraction=weighted, target_eligible_fraction=target,
                heterogeneity_shift=.25 * min(w) if not profile.startswith('uniform_') else 0.,
                empirical_legal_calibration=False)
