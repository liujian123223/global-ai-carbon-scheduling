"""Attributed WAN operating carbon; all LP carbon coefficients are tonnes/GB.

The low-input study starts transfers at integer UTC hours and completes each
transfer within that hour. Transmission is charged at release, never execution.
This is an allocation model, not a measured marginal network power model.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

PROTOCOL = 'capital_wgs84_distance_endpoint_hourly_yearly_efficiency_24h_v2'


def efficiency_factor(simulation_year, decline_rate, technology_base_year):
    """Scenario reduction in kWh/GB; use simulation year, never CI reference year."""
    if not np.isfinite(decline_rate) or not 0 <= decline_rate < 1:
        raise ValueError('Annual network energy decline must be finite and in [0, 1)')
    if (not isinstance(simulation_year, (int, np.integer)) or
            not isinstance(technology_base_year, (int, np.integer)) or
            simulation_year < technology_base_year):
        raise ValueError('Integer simulation year must not precede the technology base year')
    return float((1. - decline_rate) ** (simulation_year - technology_base_year))


def load_model(config_path, countries, scale=1., distance_model='linear', *,
               simulation_year=2021, decline_rate=None, technology_base_year=None):
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    decline_rate = cfg.get('annual_energy_decline_rate', 0.) if decline_rate is None else decline_rate
    technology_base_year = cfg.get('technology_base_year', 2021) if technology_base_year is None else technology_base_year
    factor = efficiency_factor(simulation_year, decline_rate, technology_base_year)
    matrix_path = config_path.parent / cfg['distance_file']
    matrix = json.loads(matrix_path.read_text(encoding='utf-8'))
    if not np.isfinite(scale) or scale < 0:
        raise ValueError('Transmission energy scale must be finite and nonnegative')
    if distance_model not in ('linear', 'constant'):
        raise ValueError('Unknown transmission distance model')
    ids = [matrix['countries'].index(c) for c in countries]
    full = np.asarray(matrix['distance_km'], dtype=float)
    n = len(matrix['countries'])
    if full.shape != (n, n) or not np.isfinite(full).all() or np.any(full < 0):
        raise ValueError('Invalid distance matrix')
    if not np.allclose(full, full.T, atol=1e-9) or np.any(np.diag(full) != 0):
        raise ValueError('Distance matrix must be symmetric with zero diagonal')
    if np.any(full[~np.eye(n, dtype=bool)] <= 0):
        raise ValueError('Distinct representative cities require positive distances')
    reference = float(cfg['reference_kwh_per_gb'])
    distance = float(cfg['reference_distance_km'])
    if not np.isfinite([reference, distance]).all() or reference <= 0 or distance <= 0:
        raise ValueError('Reference energy and distance must be positive')
    selected = full[np.ix_(ids, ids)]
    ratio = selected / distance if distance_model == 'linear' else (~np.eye(len(ids), dtype=bool)).astype(float)
    energy = reference * scale * factor * ratio
    metadata = dict(cfg, protocol=PROTOCOL, energy_scale=float(scale), distance_model=distance_model,
        simulation_year=int(simulation_year), technology_base_year=int(technology_base_year),
        annual_energy_decline_rate=float(decline_rate), technology_energy_factor=factor,
        effective_reference_kwh_per_gb=reference * scale * factor, countries=list(countries),
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        distance_sha256=hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
        energy_kwh_per_gb=energy.tolist(), accounting_boundary='attributed_WAN_operating_electricity_only')
    return energy, metadata


def hourly_coefficients(energy, carbon_kg_per_mwh, q, rate, propagation_h, ci_model='hourly'):
    """kg/MWh is numerically g/kWh; kWh * this factor / 1e6 gives tonnes."""
    energy, ci = np.asarray(energy, float), np.asarray(carbon_kg_per_mwh, float)
    C = len(energy)
    if energy.shape != (C, C) or ci.ndim != 2 or ci.shape[0] != C:
        raise ValueError('Unexpected network energy/carbon dimensions')
    if not np.isfinite(ci).all() or np.any(ci < 0):
        raise ValueError('Network allocation requires finite nonnegative direct carbon factors')
    q, lag = np.asarray(q, float), np.asarray(propagation_h, float)
    if rate <= 0 or np.max(q / rate, initial=0.) + np.max(lag, initial=0.) >= 1.:
        raise ValueError('Release-hour carbon requires all transfers to finish in that UTC hour')
    if ci_model == 'period_mean':
        ci = np.broadcast_to(ci.mean(axis=1, keepdims=True), ci.shape)
    elif ci_model != 'hourly':
        raise ValueError('Unknown network carbon-factor model')
    return energy[:, :, None] * (ci[:, None, :] + ci[None, :, :]) * .5 / 1e6


def account_schedule(frame, carbon_per_gb, energy_per_gb):
    """Count each decoded assignment once using actual bytes, not reserved ports."""
    if frame.empty:
        frame['transmission_energy_kwh'] = np.empty(0)
        frame['transmission_carbon_tco2'] = np.empty(0)
        return 0., 0.
    origin = frame.source_country_id.to_numpy(dtype=int)
    dest = frame.execution_country_id.to_numpy(dtype=int)
    release = frame.source_hour.to_numpy(dtype=int)
    volume = frame.input_gb.to_numpy(dtype=float)
    frame['transmission_energy_kwh'] = volume * energy_per_gb[origin, dest]
    frame['transmission_carbon_tco2'] = volume * carbon_per_gb[origin, dest, release]
    return float(frame.transmission_energy_kwh.sum()), float(frame.transmission_carbon_tco2.sum())


def augment_annual(annual, records, mode, scale, distance_model, ci_model, *,
                   decline_rate=0., technology_base_year=2021):
    """Keep legacy DC-only columns explicit; add the comparable total-carbon metric."""
    annual = annual.copy()
    lookup = {(r['scenario'], r['year'], r['method']): r for r in records}
    if len(lookup) != len(records):
        raise ValueError('Duplicate transmission method summaries')
    energy, carbon = [], []
    for row in annual.itertuples(index=False):
        key = (row.scenario, int(row.year), row.method)
        if row.method in ('local_time_shift_lp', 'local_immediate_training_overflow_constrained'):
            e, c = 0., 0.
        else:
            if key not in lookup:
                raise ValueError(f'Missing completed transmission accounting: {key}')
            e, c = lookup[key]['transmission_energy_kwh'], lookup[key]['transmission_carbon_tco2']
        energy.append(e)
        carbon.append(c)
    annual['transmission_objective_mode'] = mode
    annual['transmission_energy_scale'] = scale
    annual['network_annual_energy_decline_rate'] = decline_rate
    annual['network_technology_base_year'] = technology_base_year
    annual['network_technology_energy_factor'] = [efficiency_factor(int(y), decline_rate, technology_base_year)
                                                 for y in annual.year]
    annual['transmission_distance_model'] = distance_model
    annual['transmission_ci_model'] = ci_model
    annual['transmission_energy_kwh'] = energy
    annual['transmission_carbon_tco2'] = carbon
    annual['baseline_transmission_carbon_tco2'] = 0.
    annual['baseline_total_carbon_tco2'] = annual.baseline_carbon_tco2
    annual['optimized_total_carbon_tco2'] = annual.optimized_carbon_tco2 + annual.transmission_carbon_tco2
    annual['dc_only_carbon_reduction_tco2'] = annual.baseline_carbon_tco2 - annual.optimized_carbon_tco2
    annual['net_carbon_reduction_tco2'] = annual.baseline_total_carbon_tco2 - annual.optimized_total_carbon_tco2
    annual['net_carbon_reduction_pct'] = np.divide(annual.net_carbon_reduction_tco2,
        annual.baseline_total_carbon_tco2, out=np.full(len(annual), np.nan),
        where=annual.baseline_total_carbon_tco2.to_numpy() != 0)  # fraction, like original *_pct
    annual['carbon_accounting_scope'] = 'DC_direct_plus_attributed_WAN_operating; common_traffic_excluded'
    return annual
