"""Derive uniform PUE from full-year LI IT energy using unchanged model functions."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from design import VERSION, load_source, regional_values, uniform_value
from timezone_workload import TimezoneContext, array_hash, shift_annual


def prepare(runner, profiles, scenarios, timezone_config, output, evaluation_hours=8760):
    """No scheduling solve. Full-year weights are used even for a short smoke run."""
    opt = runner.opt
    profile, offline_profile = profiles
    runner._validate_direct_offline_profile(profile, offline_profile)
    if profile.n_intervals != 4440 or offline_profile.n_intervals != 4440:
        raise ValueError('PUE weights require the complete 4440-hour input cache')
    countries = list(opt.DEFAULT_COUNTRIES)
    source = load_source()
    hardware = opt.HardwarePowerConfig()
    hardware.validate()
    factors = opt._resolve_ai_capacity_factors(2030, 1, None)
    timestamps = pd.date_range('2030-01-01', periods=8760, freq='h', tz='UTC')
    tz = TimezoneContext(timezone_config, 'capital-standard', Path(output))
    offsets = tz.offsets(countries)
    training_id = opt.TASK_TYPES.index('training')
    inference_id = opt.TASK_TYPES.index('inference')
    origins = opt._as_task_weight_table(countries, None)
    shares = np.array([opt.it_ratio[c] for c in countries], dtype=float)
    year_index = 2030 - opt.DATA_YEAR_START
    result = dict(protocol=VERSION, year=2030, countries=countries,
                  weighting_hours=8760, evaluation_hours=evaluation_hours,
                  capacity_calibration_factors={str(k): v for k, v in factors.items()},
                  country_region=source['country_region'], scenarios={})
    rows = []
    for scenario in scenarios:
        column = opt.SCENARIO_COL_MAP[scenario]
        it_mw = float(opt.it_capacity[year_index, column]) * 1e3 * factors[2030] * shares
        capacities = opt._resource_capacity(it_mw, hardware)
        reference = np.array([opt.PUE[c][year_index, column] for c in countries], dtype=float)

        def expand(p):
            interval = opt._scale_workload_to_capacity(
                profile=p, global_resource_capacity=capacities.sum(axis=0), max_resource_utilization=1.)
            return opt._hourly_load_from_intervals(
                interval_load=interval, interval_index=p.interval_index,
                interval_hours=p.interval_hours, target_timestamps=timestamps, relative_trace=p.relative_time)

        hourly = expand(profile)
        direct = expand(offline_profile)
        weights = opt._build_execution_weights(countries=countries, country_it_mw=it_mw,
            origin_weights=origins, execution_policy='capacity', inference_origin_fraction=.75,
            other_origin_fraction=.50, task_execution_weights=None)
        all_types = shift_annual(hourly[:, None, :, :] * weights[:, :, None, None], offsets, 1)
        training = shift_annual(hourly[training_id][None, :, :] * origins[training_id, :, None, None], offsets, 0)
        offline = shift_annual(direct[inference_id][None, :, :] * weights[inference_id, :, None, None], offsets, 0)
        # Match the engine's operation order, including its online-load clipping.
        fixed = np.maximum(all_types[inference_id] - offline, 0.)
        for k, task in enumerate(opt.TASK_TYPES):
            if task not in ('training', 'inference'):
                fixed += all_types[k]
        baseline = fixed + training + offline
        evaluated = opt._evaluate_country_hourly_carbon(
            country_it_mw=it_mw, country_resource_load=baseline, resource_capacities=capacities,
            pue=reference, hourly_emission_kg_per_mwh=np.zeros((len(countries), 8760)),
            hardware_config=hardware, max_resource_utilization=1.)
        # Carbon is not used in PUE weighting. These are preparation inputs, not simulation outcomes.
        annual_it = evaluated['it_energy_mwh'].sum(axis=1)
        uniform = uniform_value(reference.tolist(), annual_it.tolist())
        regional = regional_values(countries, scenario, source)
        vectors = dict(reference=reference.tolist(), uniform=[uniform] * len(countries), regional=regional)
        energy = {key: float(np.dot(annual_it, value)) for key, value in vectors.items()}
        if not np.isclose(energy['reference'], energy['uniform'], rtol=1e-12, atol=1e-6):
            raise RuntimeError('Uniform PUE does not preserve full-year LI facility energy')
        result['scenarios'][scenario] = dict(pue=vectors, uniform_pue=uniform,
            annual_li_it_mwh=annual_it.tolist(), li_facility_mwh=energy,
            resource_capacity_sha256=array_hash(capacities), country_it_mw_sha256=array_hash(it_mw),
            baseline_load_sha256=array_hash(baseline[..., :evaluation_hours]),
            annual_baseline_load_sha256=array_hash(baseline),
            original_pue_sha256=array_hash(reference))
        for i, country in enumerate(countries):
            rows.append(dict(scenario=scenario, year=2030, country=country,
                region=source['country_region'][country], annual_li_it_mwh=annual_it[i],
                reference_pue=reference[i], uniform_pue=uniform, regional_pue=regional[i]))
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    parameter_path = destination/'pue_parameters.json'
    if parameter_path.exists() and json.loads(parameter_path.read_text(encoding='utf-8')) != result:
        raise ValueError('Existing PUE preparation differs; use a new output directory')
    parameter_path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    with (destination/'pue_inputs.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


class PUEOverride:
    """Isolated in-memory input override; observe consistency without changing the solver."""
    def __init__(self, runner, parameters, scenario, variant, hours, output):
        self.runner, self.opt = runner, runner.opt
        self.parameters, self.scenario, self.variant = parameters, scenario, variant
        self.hours, self.output = hours, Path(output)
        self.row = parameters['scenarios'][scenario]
        self.selected = np.asarray(self.row['pue'][variant], dtype=float)
        self.original_pue = self.opt.PUE
        self.original_evaluate = self.opt._evaluate_country_hourly_carbon
        self.original_factors = self.opt._resolve_ai_capacity_factors
        self.calls = 0
        self.baseline_seen = False
        self.actual_baseline_facility_mwh = None

    def __enter__(self):
        if self.parameters['protocol'] != VERSION or self.hours != self.parameters['evaluation_hours']:
            raise ValueError('Parameter design or evaluation horizon differs')
        if list(self.opt.DEFAULT_COUNTRIES) != self.parameters['countries']:
            raise ValueError('Country order differs')
        y, col = 2030 - self.opt.DATA_YEAR_START, self.opt.SCENARIO_COL_MAP[self.scenario]
        reference = np.array([self.original_pue[c][y, col] for c in self.parameters['countries']])
        if array_hash(reference) != self.row['original_pue_sha256']:
            raise ValueError('Original PUE changed after preparation')
        copied = {c: np.array(values, copy=True) for c, values in self.original_pue.items()}
        for i, country in enumerate(self.parameters['countries']):
            copied[country][y, col] = self.selected[i]
        self.opt.PUE = copied

        def factors(*args, **kwargs):
            result = self.original_factors(*args, **kwargs)
            if {str(k): v for k, v in result.items()} != self.parameters['capacity_calibration_factors']:
                raise RuntimeError('Capacity calibration changed')
            return result

        def evaluate(*args, **kwargs):
            from inspect import signature
            values = signature(self.original_evaluate).bind(*args, **kwargs).arguments
            if not np.array_equal(values['pue'], self.selected):
                raise RuntimeError('Evaluation did not use the selected PUE')
            if array_hash(values['resource_capacities']) != self.row['resource_capacity_sha256']:
                raise RuntimeError('Resource capacities changed')
            if array_hash(values['country_it_mw']) != self.row['country_it_mw_sha256']:
                raise RuntimeError('Installed IT capacities changed')
            result = self.original_evaluate(*args, **kwargs)
            self.calls += 1
            if array_hash(values['country_resource_load']) == self.row['baseline_load_sha256']:
                self.baseline_seen = True
                self.actual_baseline_facility_mwh = float(result['facility_energy_mwh'].sum())
                if self.hours == 8760:
                    if not np.allclose(result['it_energy_mwh'].sum(axis=1), self.row['annual_li_it_mwh'], rtol=1e-12, atol=1e-6):
                        raise RuntimeError('LI IT-energy weights differ from the actual baseline')
            return result

        self.opt._resolve_ai_capacity_factors = factors
        self.opt._evaluate_country_hourly_carbon = evaluate
        return self

    def finalize(self):
        if not self.baseline_seen or not self.calls:
            raise RuntimeError('The prepared unchanged LI workload was not observed in the engine')
        data = dict(protocol=VERSION, scenario=self.scenario, variant=self.variant,
            evaluated_hours=self.hours, annual_weights_hours=8760, short_debug_run=self.hours != 8760,
            baseline_load_verified=self.baseline_seen, evaluation_calls_checked=self.calls,
            capacity_calibration_factors=self.parameters['capacity_calibration_factors'],
            resource_capacity_sha256=self.row['resource_capacity_sha256'],
            baseline_load_sha256=self.row['baseline_load_sha256'], selected_pue=self.selected.tolist(),
            original_pue=self.row['pue']['reference'],
            actual_li_facility_energy_mwh=self.actual_baseline_facility_mwh,
            annual_li_facility_energy_mwh_from_preparation=self.row['li_facility_mwh'][self.variant])
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output/'pue_run_audit.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')

    def __exit__(self, *exc):
        self.opt.PUE = self.original_pue
        self.opt._evaluate_country_hourly_carbon = self.original_evaluate
        self.opt._resolve_ai_capacity_factors = self.original_factors
