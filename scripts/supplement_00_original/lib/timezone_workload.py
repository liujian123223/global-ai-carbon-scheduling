"""Conservative capital-standard-time input mapping; no scheduling/network changes."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/capital_timezones.json'
ANNUAL_HOURS = 8760


def array_hash(value):
    array = np.ascontiguousarray(value, dtype=np.float64)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def shift_annual(values, offsets, country_axis):
    """Read local index (UTC + offset), with hourly-overlap weights and no crop."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != ANNUAL_HOURS:
        raise ValueError('Expand the workload to 8760 hours BEFORE timezone mapping')
    if country_axis < 0 or country_axis >= values.ndim - 1:
        raise ValueError('Country axis must precede the time axis')
    if values.shape[country_axis] != len(offsets):
        raise ValueError('Country count and offsets differ')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Workload must be finite and nonnegative')
    by_country = np.moveaxis(values, country_axis, 0)
    mapped = np.empty_like(by_country)
    for c, offset in enumerate(offsets):
        if not math.isfinite(offset) or not -12 <= offset <= 14:
            raise ValueError('Invalid fixed UTC offset')
        integer = math.floor(offset)
        fraction = offset - integer
        mapped[c] = np.roll(by_country[c], -integer, axis=-1)
        if fraction:
            mapped[c] *= 1 - fraction
            mapped[c] += fraction * np.roll(by_country[c], -(integer + 1), axis=-1)
    return np.moveaxis(mapped, 0, country_axis)


def seam_masks(offsets, hours, trace_cycle_hours, enabled=True):
    """Origin-template seams only; union of both overlap contributors for fractions.

    The system mask is the union across countries. These flags do not claim to
    identify every propagated scheduling effect of a seam.
    """
    transitions = np.arange(1, hours)
    masks = np.zeros((len(offsets), len(transitions)), dtype=bool)
    if trace_cycle_hours <= 0:
        return masks
    for c, offset in enumerate(offsets):
        if not enabled:
            masks[c] = transitions % trace_cycle_hours == 0
            continue
        integer = math.floor(offset)
        shifts = [integer] + ([integer + 1] if offset != integer else [])
        for shift in shifts:
            original = (transitions + shift) % ANNUAL_HOURS
            # Includes the artificial annual wrap at local index zero.
            masks[c] |= original % trace_cycle_hours == 0
    return masks


class TimezoneContext:
    phase_hours = 0  # Common positive delay of the load template, not a UTC offset.

    def __init__(self, config_path, mode, output):
        if mode not in ('capital-standard', 'none'):
            raise ValueError('Unknown workload timezone mode')
        self.config_path = Path(config_path).resolve()
        payload = self.config_path.read_bytes()
        self.config = json.loads(payload)
        if (self.config['schema_version'] != 1 or self.config['annual_hours'] != ANNUAL_HOURS
                or self.config['daylight_saving'] is not False):
            raise ValueError('Only fixed standard offsets on a 8760-hour calendar are supported')
        self.table = {row['country']: row for row in self.config['countries']}
        if len(self.table) != 24 or len(self.table) != len(self.config['countries']):
            raise ValueError('Timezone configuration must contain 24 unique countries')
        for row in self.table.values():
            offset = row['utc_offset_hours']
            if not math.isfinite(offset) or not -12 <= offset <= 14:
                raise ValueError('Invalid configured UTC offset')
        self.config_hash = hashlib.sha256(payload).hexdigest()
        self.mode = mode
        self.enabled = mode == 'capital-standard'
        self.output = Path(output)

    def offsets(self, countries):
        missing = set(countries) - self.table.keys()
        if missing or len(set(countries)) != len(countries):
            raise ValueError(f'Unknown/duplicate countries in timezone mapping: {sorted(missing)}')
        return [float(self.table[c]['utc_offset_hours']) if self.enabled else 0. for c in countries]

    def seam_masks(self, countries, hours, trace_cycle_hours):
        return seam_masks([o - self.phase_hours for o in self.offsets(countries)], hours, trace_cycle_hours, self.enabled)

    def transform(self, country_type_load, training_load, offline_load, *, countries,
                  task_types, resources, target_hours, source_hours, scenario, year,
                  carbon, timestamps, resource_capacities, pue, evaluate):
        offsets = self.offsets(countries)
        originals = [country_type_load, training_load, offline_load]
        if not 1 <= target_hours <= ANNUAL_HOURS:
            raise ValueError('Invalid evaluation horizon')
        carbon_before = array_hash(carbon)
        groups = [('all_task_types', list(task_types), country_type_load),
                  ('training_origin', ['training'], training_load[None]),
                  ('offline_subset', ['offline_inference'], offline_load[None])]
        mapped, audit = [], []
        for label, names, original in groups:
            shifted = shift_annual(original, offsets, 1) if self.enabled else original.copy()
            if self.phase_hours:
                shifted = np.roll(shifted, self.phase_hours, axis=-1)
            before = original.sum(axis=-1)
            after = shifted.sum(axis=-1)
            relative = np.abs(after - before) / np.maximum(1., np.abs(before))
            if relative.max(initial=0) > 1e-12:
                raise ValueError(f'Annual resource-work conservation failed for {label}')
            selected = shifted[..., :target_hours].copy()
            mapped.append(selected)
            selected_sums = selected.sum(axis=-1)
            for k, name in enumerate(names):
                for c, country in enumerate(countries):
                    for r, resource in enumerate(resources):
                        audit.append(dict(input_group=label, task_type=name, country=country,
                            resource=resource, utc_offset_hours=offsets[c], template_hours=original.shape[-1],
                            evaluated_hours=target_hours, before_template_work=float(before[k, c, r]),
                            after_template_work=float(after[k, c, r]),
                            relative_conservation_error=float(relative[k, c, r]),
                            evaluated_work=float(selected_sums[k, c, r])))
        result = (mapped[0], mapped[1][0], mapped[2][0])
        training_id = list(task_types).index('training')
        # Replace training allocation with the model's separately weighted origin allocation.
        old_baseline = country_type_load[..., :target_hours].sum(axis=0) - country_type_load[training_id, ..., :target_hours] + training_load[..., :target_hours]
        new_baseline = result[0].sum(axis=0) - result[0][training_id] + result[1]
        before_eval, after_eval = evaluate(old_baseline), evaluate(new_baseline)
        old_energy = float(before_eval['facility_energy_mwh'].sum())
        new_energy = float(after_eval['facility_energy_mwh'].sum())
        energy_delta = (new_energy / old_energy - 1) * 100 if old_energy else None
        # Inspecting original/shared arrays is deliberately read-only.
        if array_hash(carbon) != carbon_before:
            raise ValueError('Carbon series changed during workload mapping')
        stamp = f'{scenario.lower().replace(" ", "_").replace("-", "_")}_{year}'
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / f'Timezone_Load_Audit_{stamp}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
        metadata = dict(protocol=self.config['protocol'], mode=self.mode, timezone_config_sha256=self.config_hash,
            source_profile_hours=int(source_hours), full_paper_trace=source_hours == 4440,
            annual_alignment_hours=ANNUAL_HOURS if self.enabled else None,
            evaluated_hours=target_hours, short_debug_run=target_hours != ANNUAL_HOURS,
            full_year_conservation_checked=self.enabled or target_hours == ANNUAL_HOURS,
            max_relative_conservation_error=max(row['relative_conservation_error'] for row in audit),
            trace_hour_zero=self.config['trace_hour_zero'], phase_hours=self.phase_hours, daylight_saving=False,
            utc_start=str(timestamps[0]), utc_end=str(timestamps[-1]),
            countries=[dict(country=c, capital=self.table[c]['capital'], effective_offset_hours=o)
                       for c, o in zip(countries, offsets)],
            carbon_sha256_before=carbon_before, carbon_sha256_after=array_hash(carbon),
            baseline_load_sha256=array_hash(new_baseline),
            mapped_input_sha256=[array_hash(x) for x in result],
            input_template_sha256=[array_hash(x) for x in originals],
            resource_capacity_sha256=array_hash(resource_capacities), pue_sha256=array_hash(pue),
            pre_timezone_li_energy_mwh=old_energy, timezone_li_energy_mwh=new_energy,
            li_energy_change_pct=energy_delta,
            calibration_policy='preserve_v6_capacity_factors_report_alignment_energy_effect_no_silent_rescaling',
            calibration_scope='full_year' if target_hours == ANNUAL_HOURS else 'debug_prefix_not_annual_calibration',
            trace_seam_policy='shifted_origin_template_seams_and_annual_wrap_fractional_union_system_union',
            task_deadlines='unchanged_UTC_hour_indices_with_original_year_end_truncation',
            transmission_policy='unchanged_fixed_bandwidth_complete_input_no_extra_timezone_delay')
        (self.output / f'Timezone_Alignment_{stamp}.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return result
