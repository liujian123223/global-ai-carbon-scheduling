"""Attach the eligibility extension to the original annual JSM and SM paths."""
import csv
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
from design import eligibility_rates
from lp_extension import EligibilityLP


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def digest_array(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    h.update(memoryview(value).cast('B'))
    return h.hexdigest()


class Runtime:
    def __init__(self, profile, runner, original_args):
        self.profile, self.runner = profile, runner
        self.output = Path(original_args.output_dir)
        self.countries = list(original_args.countries or runner.opt.DEFAULT_COUNTRIES)
        self.input_info = None
        self.type_rows, self.country_rows, self.route_rows = [], [], []

    def inputs(self, data):
        source = np.asarray(data['source_type_country_load'])
        if tuple(data['task_type_names']) != ('training', 'offline_inference'):
            raise ValueError('Unexpected workload type order')
        if source.shape[-1] != 8760 or len(self.countries) != 24:
            raise ValueError('Formal eligibility cases require the original 24 countries and 8760 hours')
        gpu = self.runner.opt.RESOURCES.index('gpu')
        totals = source[:, :, gpu, :].sum(axis=(1, 2))
        config = eligibility_rates(self.profile, *totals)
        hashes = {k: digest_array(data[k]) for k in ('source_type_country_load', 'capacity_limit',
                  'fixed_for_optimization', 'baseline_movable_type_load', 'resource_capacities',
                  'country_it_mw', 'pue', 'hourly_emission_kg_per_mwh', 'allowed_destination_mask')}
        information = dict(**config, countries=self.countries, hours=8760,
                           commit_hours=int(data['commit_hours']), input_sha256=hashes,
                           workload_allocation='original', eligibility_is_not_actual_migration=True)
        if self.input_info is not None and information != self.input_info:
            raise RuntimeError('JSM/SM annual inputs or eligibility budgets differ')
        if self.input_info is None:
            self.input_info = information
            write_json(self.output / 'Eligibility_Input.json', information)
            allowed = np.asarray(data['allowed_destination_mask'], dtype=int)
            write_csv(self.output / 'Permission_Matrix.csv', [dict(origin=c, **dict(zip(self.countries, row.tolist())))
                      for c, row in zip(self.countries, allowed)])
            print(f'[permission] {self.profile}: training={config["rates"][0]:.8%}, '
                  f'offline={config["rates"][1]:.8%}; annual eligible GPU work='
                  f'{config["weighted_eligible_fraction"]:.8%}; original workload retained.', flush=True)
        return source, gpu, config

    def attach(self):
        original = self.runner._solve_flexible_migration_windowed
        signature = inspect.signature(original)

        def windowed(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            data = bound.arguments
            source, gpu, config = self.inputs(data)
            method = data['progress_prefix'].rpartition(' ')[-1]
            commit = data['commit_hours']
            beginnings = iter(begin for begin in range(0, source.shape[-1], commit)
                               if np.any(source[..., begin:begin + commit] > 1e-12))
            totals = np.zeros((2, len(self.countries), len(self.countries)))
            counts = np.zeros((3, 2), dtype=int)
            source_seen = np.zeros((2, len(self.countries)))
            max_excess = 0.
            audit_path = self.output / 'Eligibility_Window_Audit.csv'

            def observe(local, gpu_id, result, shares, routes, active, candidates, reached):
                nonlocal max_excess
                begin = next(beginnings)
                totals[:] += routes
                source_seen[:] += local[:, :, gpu_id, :].sum(axis=2)
                for index, values in enumerate((active, candidates, reached)):
                    counts[index] += values.sum(axis=(1, 2))
                max_excess = max(max_excess, result['info']['eligibility_max_excess'])
                row = dict(profile=self.profile, method=method, source_begin=begin,
                           window=begin // commit + 1, total_windows=(source.shape[-1] + commit - 1) // commit,
                           **{k: v for k, v in result['info'].items() if k.startswith('eligibility_')})
                with audit_path.open('a', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                print(f'[permission][{method}] {row["window"]}/{row["total_windows"]} '
                      f'cap-reached={result["info"]["eligibility_cap_reached_groups"]}; '
                      f'cap-excess={max_excess:.3g}', flush=True)

            status = 'failed'
            try:
                with EligibilityLP(config['rates'], observe).installed():
                    answer = original(*args, **kwargs)
                np.testing.assert_allclose(source_seen, source[:, :, gpu, :].sum(axis=2), rtol=1e-12, atol=1e-6)
                status = 'completed'
                return answer
            finally:
                for k, name in enumerate(config['type_names']):
                    annual_work = config['annual_gpu_hours'][k]
                    self.type_rows.append(dict(profile=self.profile, method=method, task_type=name, status=status,
                        eligible_fraction=config['rates'][k], source_gpu_hours=annual_work,
                        eligible_gpu_hours=config['annual_eligible_gpu_hours'][k],
                        migrated_gpu_hours=float(totals[k].sum()), actual_migrated_fraction=float(totals[k].sum() / annual_work),
                        arrival_groups=int(counts[0, k]), foreign_candidate_groups=int(counts[1, k]),
                        cap_reached_groups=int(counts[2, k]), max_cap_excess=max_excess))
                    for o, country in enumerate(self.countries):
                        work = float(source[k, o, gpu].sum())
                        self.country_rows.append(dict(profile=self.profile, method=method, task_type=name,
                            country=country, status=status, source_gpu_hours=work, eligible_fraction=config['rates'][k],
                            migrated_out_gpu_hours=float(totals[k, o].sum()), migrated_in_gpu_hours=float(totals[k, :, o].sum())))
                    for o, d in np.argwhere(totals[k] > 0):
                        self.route_rows.append(dict(profile=self.profile, method=method, task_type=name, status=status,
                            origin=self.countries[o], destination=self.countries[d], migrated_gpu_hours=float(totals[k, o, d])))
                self.save()

        self.runner._solve_flexible_migration_windowed = windowed

    def save(self):
        write_csv(self.output / 'Eligibility_Method_Type_Summary.csv', self.type_rows)
        write_csv(self.output / 'Eligibility_Country_Type_Summary.csv', self.country_rows)
        write_csv(self.output / 'Eligibility_Route_Summary.csv', self.route_rows)
