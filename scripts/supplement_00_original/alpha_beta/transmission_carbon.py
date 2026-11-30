"""Task-specific WAN carbon allocated to actual sending and receiving hours.

The energy model is unchanged: half of route kWh is attributed to each endpoint.
Constant-rate transfer bytes, not hourly port reservations, determine the weights.
"""
import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[1] / 'lib/transmission_carbon.py'
_spec = importlib.util.spec_from_file_location('_alpha_beta_legacy_carbon', _path)
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)
efficiency_factor = legacy.efficiency_factor
augment_annual = legacy.augment_annual
PROTOCOL = 'endpoint_actual_byte_hours_by_task_yearly_efficiency_v1'


def load_model(*args, **kwargs):
    energy, metadata = legacy.load_model(*args, **kwargs)
    metadata.update(protocol=PROTOCOL,
        endpoint_energy_shares=[.5, .5],
        hourly_allocation='constant_rate_actual_bytes; receiver shifted by RTT/2',
        infeasible_tail='no wrap/extrapolation; incomplete transfers excluded by readiness constraints')
    return energy, metadata


def _integral(prefix, hourly, positions):
    """Integral of piecewise-constant hourly CI, inside [0, H]."""
    x = np.clip(positions, 0., len(hourly))
    whole = np.floor(x).astype(int)
    fraction = x - whole
    return prefix[whole] + fraction * hourly[np.minimum(whole, len(hourly) - 1)]


def hourly_coefficients(energy, carbon_kg_per_mwh, q, rate, propagation_h, ci_model='hourly'):
    """Return tonnes/GB with shape (task, origin, destination, release hour)."""
    energy, ci, q, lag = map(lambda x: np.asarray(x, float),
                            (energy, carbon_kg_per_mwh, q, propagation_h))
    C = len(energy)
    if (energy.shape != (C, C) or ci.ndim != 2 or ci.shape[0] != C or ci.shape[1] == 0
            or q.ndim != 1 or not len(q) or lag.shape != (C, C)):
        raise ValueError('Unexpected network energy/carbon/task dimensions')
    if (not np.isfinite(rate) or rate <= 0
            or any(not np.isfinite(v).all() or np.any(v < 0) for v in (energy, ci, q, lag))):
        raise ValueError('Network parameters and carbon factors must be finite and nonnegative; rate positive')
    if np.any(np.diag(energy) != 0) or np.any(np.diag(lag) != 0):
        raise ValueError('Local assignments require zero incremental WAN energy and propagation')
    if ci_model == 'period_mean':
        ci = np.broadcast_to(ci.mean(axis=1, keepdims=True), ci.shape)
    elif ci_model != 'hourly':
        raise ValueError('Unknown network carbon-factor model')
    K, H = len(q), ci.shape[1]
    same_hour = energy[:, :, None] * (ci[:, None, :] + ci[None, :, :]) * .5 / 1e6
    durations = q / rate
    if np.max(durations) + np.max(lag) < 1.:
        # Preserve the exact arithmetic of all existing beta=1 comparisons.
        return np.broadcast_to(same_hour, (K, C, C, H))
    result = np.zeros((K, C, C, H))
    prefix = np.concatenate((np.zeros((C, 1)), np.cumsum(ci, axis=1)), axis=1)
    release = np.arange(H, dtype=float)
    for k, duration in enumerate(durations):
        if duration == 0 or duration + np.max(lag) < 1.:
            result[k] = same_hour
            continue
        sender = np.array([(_integral(prefix[o], ci[o], release + duration) - prefix[o, :-1])
                           / duration for o in range(C)])
        for o in range(C):
            for d in range(C):
                if o == d:
                    continue
                begin = release + lag[o, d]
                end = begin + duration
                receiver = (_integral(prefix[d], ci[d], end) - _integral(prefix[d], ci[d], begin)) / duration
                values = energy[o, d] * .5 * np.maximum(sender[o] + receiver, 0.) / 1e6
                # No candidate can execute if its input is incomplete at H.
                # Zero placeholders are never used by a feasible assignment.
                result[k, o, d] = np.where(end <= H, values, 0.)
    return result


def account_schedule(frame, carbon_per_gb, energy_per_gb):
    """Use the same task/route/release coefficients as the optimization objective."""
    if frame.empty:
        frame['transmission_energy_kwh'] = np.empty(0)
        frame['transmission_carbon_tco2'] = np.empty(0)
        return 0., 0.
    carbon = np.asarray(carbon_per_gb)
    origin = frame.source_country_id.to_numpy(dtype=int)
    dest = frame.execution_country_id.to_numpy(dtype=int)
    release = frame.source_hour.to_numpy(dtype=int)
    volume = frame.input_gb.to_numpy(dtype=float)
    if not np.isfinite(volume).all() or np.any(volume < 0):
        raise ValueError('Actual transferred bytes must be finite and nonnegative')
    ready = frame.input_complete_h.to_numpy(dtype=float)
    if np.any((volume > 0) & (~np.isfinite(ready) | (ready > carbon.shape[-1] + 1e-9))):
        raise ValueError('Cannot account for a transfer beyond the available carbon horizon')
    if carbon.ndim == 4:
        task = frame.movable_type_id.to_numpy(dtype=int)
        coefficients = carbon[task, origin, dest, release]
    elif carbon.ndim == 3:
        coefficients = carbon[origin, dest, release]
    else:
        raise ValueError('Expected task/route/hour or route/hour carbon coefficients')
    frame['transmission_energy_kwh'] = volume * energy_per_gb[origin, dest]
    frame['transmission_carbon_tco2'] = volume * coefficients
    return float(frame.transmission_energy_kwh.sum()), float(frame.transmission_carbon_tco2.sum())
