"""Read-only failure evidence. Does not change an LP, its solver, or acceptance rules."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import traceback

import numpy as np
from scipy import sparse


class NetworkLPDiagnosticError(RuntimeError):
    def __init__(self, message, details, raw_solution=None):
        super().__init__(message)
        self.diagnostics = details
        self.raw_solution = raw_solution


def _stats(values):
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    positive = np.abs(finite[finite != 0])
    return dict(count=int(values.size), nonfinite=int(values.size - finite.size),
                minimum=float(finite.min()) if finite.size else None,
                maximum=float(finite.max()) if finite.size else None,
                min_nonzero_abs=float(positive.min()) if positive.size else None,
                max_abs=float(positive.max()) if positive.size else 0.)


def lp_failure(message, result, E, d, U, b, raw_rows, source, records, policy, options, lp_method):
    """Only called after the existing solver/status/residual check has failed."""
    raw = None if result.x is None else np.asarray(result.x, dtype=float)
    details = dict(stage='solver_status' if not result.success else 'postsolve_feasibility',
                   solver_success=bool(result.success), solver_status=int(result.status),
                   solver_message=str(result.message), iterations=int(result.nit or 0),
                   lp_method=lp_method, solver_options=dict(options), execution_policy=policy,
                   acceptance_tolerance=1e-7, variables=int(U.shape[1]),
                   equality_rows=int(E.shape[0]), inequality_rows=int(U.shape[0]),
                   normalized_inequality_coefficients=_stats(U.data),
                   original_inequality_coefficients=_stats(raw_rows.data),
                   original_rhs=_stats(raw_rows.rhs))
    details['row_scaling'] = ('max_abs_coefficient_and_rhs' if hasattr(raw_rows, 'scale')
                              else 'legacy_residual_rhs')
    if raw is None or not np.isfinite(raw).all():
        details['raw_solution'] = None if raw is None else _stats(raw)
        return NetworkLPDiagnosticError(message, details, raw)
    clipped = np.maximum(raw, 0.)  # Mirror, never replace, the existing decoder treatment.
    eraw, eclip = E @ raw - d, E @ clipped - d
    uraw, uclip = U @ raw - b, U @ clipped - b
    details.update(raw_min_share=float(raw.min()), raw_max_share=float(raw.max()),
                   negative_share_count=int(np.count_nonzero(raw < 0)),
                   sum_removed_negative_share=float(-raw[raw < 0].sum()),
                   raw_bound_violation=float(max(0., -raw.min(), raw.max() - 1.)),
                   raw_conservation_error=float(np.max(abs(eraw), initial=0.)),
                   clipped_conservation_error=float(np.max(abs(eclip), initial=0.)),
                   raw_inequality_error=float(np.max(uraw, initial=0.)),
                   clipped_inequality_error=float(np.max(uclip, initial=0.)))
    for key in ('eqlin', 'ineqlin', 'lower', 'upper'):
        component = getattr(result, key, None)
        residual = getattr(component, 'residual', None)
        if residual is not None:
            details['solver_reported_' + key + '_residual'] = _stats(residual)
    groups = np.column_stack(np.where(np.any(source > 1e-12, axis=2)))
    worst = np.argsort(np.maximum(abs(eraw), abs(eclip)))[-5:][::-1]
    details['worst_equalities'] = [dict(row=int(i), movable_type_id=int(groups[i, 0]),
        source_country_id=int(groups[i, 1]), source_hour_in_window=int(groups[i, 2]),
        target=float(d[i]), raw_error=float(eraw[i]), clipped_error=float(eclip[i])) for i in worst]
    original = raw_rows.original
    original_rhs = np.asarray(raw_rows.rhs)
    raw_usage, clipped_usage = original @ raw, original @ clipped
    _, C, R, H = source.shape
    cap_count, port_count = C * R * H, C * H
    worst = np.argsort(np.maximum(uraw, uclip))[-5:][::-1]
    details['worst_inequalities'] = []
    for i in worst:
        if i < cap_count:
            country, resource, hour = np.unravel_index(i, (C, R, H))
            location = dict(kind='compute', country_id=int(country), resource_id=int(resource))
        else:
            incoming = i >= cap_count + port_count
            country, hour = divmod(int(i - cap_count - (port_count if incoming else 0)), H)
            location = dict(kind='in_bandwidth' if incoming else 'out_bandwidth', country_id=country)
        details['worst_inequalities'].append(dict(row=int(i), **location, hour_in_window=int(hour),
            limit_original_units=float(original_rhs[i]), raw_usage_original_units=float(raw_usage[i]),
            clipped_usage_original_units=float(clipped_usage[i]),
            clipped_excess_original_units=float(clipped_usage[i] - original_rhs[i]),
            raw_normalized_excess=float(uraw[i]), clipped_normalized_excess=float(uclip[i]),
            maximum_normalized_coefficient=float(U.getrow(i).max())))
    negative = np.flatnonzero(raw < 0)
    worst = negative[np.argsort(raw[negative])[:5]]
    details['most_negative_variables'] = [dict(column=int(i), share=float(raw[i]),
        movable_type_id=records[i][0], source_country_id=records[i][1],
        source_hour_in_window=records[i][2], execution_country_id=records[i][3],
        execution_hour_in_window=records[i][4]) for i in worst]
    suffix = ('; eq_raw={:.6g}, eq_clipped={:.6g}, capacity_raw={:.6g}, capacity_clipped={:.6g}'
              .format(details['raw_conservation_error'], details['clipped_conservation_error'],
                      details['raw_inequality_error'], details['clipped_inequality_error']))
    return NetworkLPDiagnosticError(message + suffix, details, raw)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def save_failure_snapshot(output, context, inputs, solver_arguments, error, rolling_state=None):
    """Save only a failed window. The original exception still propagates to the runner."""
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', context['method'])
    directory = Path(output) / 'Network_Failure_Diagnostics' / (
        f'{name}_w{context["window"]:04d}_h{context["source_begin"]}_{stamp}')
    directory.mkdir(parents=True, exist_ok=False)
    details = getattr(error, 'diagnostics', {})
    arguments = dict(solver_arguments)
    arguments['policy'] = details.get('execution_policy', arguments['policy'])
    np.savez_compressed(directory / 'failure_inputs.npz', **inputs)
    solution = getattr(error, 'raw_solution', None)
    if solution is not None:
        np.savez_compressed(directory / 'failure_solution.npz', raw_solution=solution)
    if rolling_state:
        np.savez_compressed(directory / 'failure_rolling_state.npz', **rolling_state)
    metadata = dict(format_version=1, diagnostic_only=True,
                    solver_retries=max(0, len(details.get('precision_attempts', [])) - 1),
                    created_utc=datetime.now(timezone.utc).isoformat(), context=context,
                    solver_arguments=arguments, exception_type=type(error).__name__,
                    error=str(error), traceback=traceback.format_exc(), details=details,
                    python=sys.version, inputs_file='failure_inputs.npz',
                    solution_file='failure_solution.npz' if solution is not None else None,
                    rolling_state_file='failure_rolling_state.npz' if rolling_state else None,
                    note='Window inputs already contain previous commitments and future reservations. '
                         'Replay does not require annual data. Hour offsets are relative to source_begin. '
                         'Saving this snapshot does not modify the active solver, constraints, validation or fallback.')
    from importlib.metadata import version
    metadata['packages'] = {name: version(name) for name in ('numpy', 'pandas', 'scipy')}
    metadata['code_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(__file__).with_name('network_lp.py'),
                  Path(__file__).with_name('batch_service.py'))}
    (directory / 'failure.json').write_text(json.dumps(_json_safe(metadata), ensure_ascii=False,
                                                     indent=2, allow_nan=False), encoding='utf-8')
    return directory
