"""Retry the SAME LP only after day/night physical-capacity verification fails.

The first solve and all acceptance limits remain unchanged. An interior-point
retry can avoid tiny negative shares whose existing nonnegative decoding would
otherwise accumulate an unacceptable physical-capacity residual. No workload,
capacity, candidate, objective, or returned schedule is repaired or clipped here.
"""
import inspect
import json
from time import perf_counter

import numpy as np

PROTOCOL = 'daynight_same_lp_ipm_physical_retry_v1'
PHYSICAL_TOLERANCE = 1e-9


class PhysicalCapacityError(RuntimeError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.diagnostics = dict(stage='physical_capacity_verification',
            precision_protocol=PROTOCOL, acceptance_tolerance=PHYSICAL_TOLERANCE,
            precision_attempts=attempts)


def _checks(result, limits, full_capacities):
    checks = {}
    for key, limit, full, label in zip(
            ('reserved_resource_hours', 'reserved_out_gb', 'reserved_in_gb'),
            limits, full_capacities, ('compute', 'out', 'in')):
        actual = np.asarray(result[key])
        if not np.isfinite(actual).all():
            raise ValueError(f'Nonfinite decoded {label} reservation')
        error = float(np.max((actual - limit) / np.maximum(full, 1.), initial=0.))
        result['info'][label + '_full_capacity_excess_fraction'] = error
        checks[label] = error
    return checks


def solve_with_physical_retry(solve_once, args, options, full_capacities):
    """One unchanged attempt, at most one IPM retry; reject if either check fails."""
    binding = inspect.signature(solve_once).bind(*args, **options)
    limits = tuple(np.asarray(binding.arguments[k]) for k in ('capacity', 'out_gb', 'in_gb'))
    if len(full_capacities) != 3:
        raise ValueError('Expected full compute/out/in capacities')
    full_capacities = tuple(np.asarray(x, dtype=float) for x in full_capacities)
    for limit, full in zip(limits, full_capacities):
        if not np.isfinite(full).all() or np.any(full < 0):
            raise ValueError('Invalid full capacity for numerical verification')
        np.broadcast_to(full, limit.shape)

    started = perf_counter()
    result = solve_once(*args, **options)
    checks = _checks(result, limits, full_capacities)
    if max(checks.values()) <= PHYSICAL_TOLERANCE:
        result['info']['daynight_precision_retries'] = 0
        return result

    attempts = [dict(lp_method=options.get('lp_method', 'highs'), checks=checks,
                     accepted=False, objective=float(result['info']['objective']))]
    previous_timing = {name: result['info'].get(name, 0.) for name in
        ('matrix_build_seconds', 'solver_seconds', 'validation_seconds', 'decode_seconds')}
    print(f'[daynight-numerics] Physical residual {max(checks.values()):.12g} exceeds '
          f'{PHYSICAL_TOLERANCE:g}; retrying the identical LP with highs-ipm.', flush=True)
    retry = dict(options)
    retry['lp_method'] = 'highs-ipm'
    retry['solver_options'] = dict(options.get('solver_options') or {})
    retry['solver_options'].update(primal_feasibility_tolerance=1e-10,
        dual_feasibility_tolerance=1e-10, ipm_optimality_tolerance=1e-12)
    # Release the rejected schedule before assembling its replacement.
    del result
    try:
        result = solve_once(*args, **retry)
        checks = _checks(result, limits, full_capacities)
    except (RuntimeError, ValueError) as exc:
        attempts.append(dict(lp_method='highs-ipm', accepted=False, error=str(exc)))
        raise PhysicalCapacityError('Day/night same-LP precision retry failed: ' + str(exc), attempts) from exc
    accepted = max(checks.values()) <= PHYSICAL_TOLERANCE
    attempts.append(dict(lp_method='highs-ipm', checks=checks, accepted=accepted,
                         objective=float(result['info']['objective'])))
    if not accepted:
        raise PhysicalCapacityError('Physical capacity verification still failed after same-LP retry: '
                                    + json.dumps(checks), attempts)
    info = result['info']
    info.update(daynight_precision_retries=1, daynight_precision_protocol=PROTOCOL,
        daynight_precision_attempts_json=json.dumps(attempts, sort_keys=True),
        accepted_lp_method='highs-ipm',
        message='Identical LP solved by IPM after physical-capacity residual rejection.')
    for name, value in previous_timing.items():
        info[name] = info.get(name, 0.) + value
    info['window_total_seconds'] = perf_counter() - started
    print(f'[daynight-numerics] Retry passed unchanged physical tolerance; '
          f'maximum residual={max(checks.values()):.12g}.', flush=True)
    return result
