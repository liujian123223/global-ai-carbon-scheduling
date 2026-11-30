"""Observation-only national carbon decomposition of the original schedules.

Energy, NOT carbon, is split 50:50 between the endpoints. For the fixed main
settings all transfers finish in their UTC release hour, as enforced by the
original carbon model. Local execution has zero incremental WAN electricity.
The observer reads decoded schedules; solver inputs and returned results are
not changed. Annual and debug outputs are never mixed.
"""
import argparse
from collections import defaultdict
import csv
from functools import wraps
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

PROTOCOL = 'fig6_endpoint_energy_half_hourly_carbon_v1'
METHODS = {'linear_programming': 'JSM', 'SM': 'SM',
           'local_time_shift_lp': 'TM', 'local_immediate_training_overflow_constrained': 'LI'}
GT = 'global_transfer_with_safeguards'
RTOL, ATOL = 1e-8, 1e-6  # Original units, not rounded plotting values.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    if not records:
        raise ValueError(f'No records to export: {path}')
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def only(directory, pattern):
    matches = list(Path(directory).glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'Expected one {pattern} in {directory}, found {len(matches)}')
    return matches[0]


def close(actual, expected, name, rtol=RTOL, atol=ATOL):
    actual, expected = float(actual), float(expected)
    if not (math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)):
        raise ValueError(f'{name}: actual={actual!r}, expected={expected!r}')


def keyed(records, fields):
    result = {tuple(r[k] for k in fields): r for r in records}
    if len(result) != len(records):
        raise ValueError(f'Duplicate records for keys {fields}')
    return result


class EndpointObserver:
    """Read each decoded assignment once, before its temporal detail is discarded."""
    def __init__(self, spec, launcher):
        self.spec, self.launcher = spec, Path(launcher)
        self.active = None
        self.data, self.audits = {}, []

    def install(self, network):
        import network_lp
        original_install = network.install_network_kernel
        original_account = network_lp.account_schedule

        def observe_account(frame, carbon_per_gb, energy_per_gb):
            answer = original_account(frame, carbon_per_gb, energy_per_gb)
            self.observe(frame, *answer)
            return answer

        @wraps(original_install)
        def install(runner, arguments, config, original_args):
            if (arguments.transmission_carbon_mode != 'joint'
                    or arguments.transmission_ci_model != 'hourly'
                    or arguments.input_factor != .1 or arguments.bandwidth_factor != 1.
                    or arguments.network_mode != 'finite' or arguments.exclude_rtt
                    or arguments.network_energy_decline_rate != .11):
                raise ValueError('Fig6 must retain the original main-study network settings')
            save = original_install(runner, arguments, config, original_args)
            original_window = runner._solve_flexible_migration_windowed
            signature = inspect.signature(original_window)
            self.countries = list(original_args.countries or runner.opt.DEFAULT_COUNTRIES)

            @wraps(original_window)
            def window(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                values = bound.arguments
                source = values['source_type_country_load']
                hours, commit = source.shape[-1], values['commit_hours']
                metadata = network.method_metadata(values['progress_prefix'], original_args, .1, 1., hours)
                method = metadata['method']
                if self.active is not None or method in self.data:
                    raise ValueError('Unexpected nested/repeated annual network solve')
                if int(metadata['year']) != self.spec['year']:
                    raise ValueError('Observer simulation year does not match job')
                tasks = list(values['task_type_names'])
                shape = (len(tasks), len(self.countries), len(self.countries))
                totals = {k: np.zeros(shape, dtype=np.float64) for k in
                          ('input_gb', 'transmission_energy_kwh', 'transmission_carbon_tco2',
                           'origin_carbon_tco2', 'destination_carbon_tco2')}
                self.data[method] = dict(totals=totals, tasks=tasks, hours=hours)
                begins = [h for h in range(0, hours, commit)
                          if np.any(source[..., h:h + commit] > 1e-12)]
                self.active = dict(method=method, ci=np.asarray(values['hourly_emission_kg_per_mwh']),
                                   begins=begins, index=0, totals=totals)
                try:
                    result = original_window(*args, **kwargs)
                    if self.active['index'] != len(begins):
                        raise ValueError('Observer did not receive exactly one schedule per active window')
                    return result
                finally:
                    self.active = None

            network_lp.account_schedule = observe_account
            runner._solve_flexible_migration_windowed = window
            return save

        network.install_network_kernel = install

    def observe(self, frame, expected_energy, expected_carbon):
        state = self.active
        if state is None or state['index'] >= len(state['begins']):
            raise ValueError('Network accounting called outside its observed rolling window')
        begin = state['begins'][state['index']]
        state['index'] += 1
        energy_sum = origin_sum = destination_sum = 0.
        count = 0
        if not frame.empty:
            k, o, d, h = [frame[name].to_numpy(dtype=int) for name in
                          ('movable_type_id', 'source_country_id', 'execution_country_id', 'source_hour')]
            h = h + begin  # Frame hours are local to the current optimization window.
            energy = frame.transmission_energy_kwh.to_numpy(dtype=float)
            carbon = frame.transmission_carbon_tco2.to_numpy(dtype=float)
            volume = frame.input_gb.to_numpy(dtype=float)
            ci = state['ci']
            if np.any(h < begin) or np.any(h >= ci.shape[1]):
                raise ValueError('Transmission hour outside the annual CI array')
            origin = .5 * energy * ci[o, h] / 1e6
            destination = .5 * energy * ci[d, h] / 1e6
            if any(not np.isfinite(a).all() or np.any(a < 0) for a in (energy, carbon, volume, origin, destination)):
                raise ValueError('Invalid nonnegative network accounting quantities')
            np.testing.assert_allclose(origin + destination, carbon, rtol=1e-10, atol=1e-9,
                                       err_msg='Endpoint carbon does not reproduce original assignment carbon')
            if np.any(energy[o == d] != 0) or np.any(carbon[o == d] != 0):
                raise ValueError('Local assignments unexpectedly have WAN energy/carbon')
            for key, amount in dict(input_gb=volume, transmission_energy_kwh=energy,
                                    transmission_carbon_tco2=carbon, origin_carbon_tco2=origin,
                                    destination_carbon_tco2=destination).items():
                np.add.at(state['totals'][key], (k, o, d), amount)
            energy_sum, origin_sum, destination_sum = map(float, (energy.sum(), origin.sum(), destination.sum()))
            count = int(np.count_nonzero(o != d))
        close(energy_sum, expected_energy, 'Window WAN electricity', rtol=1e-10)
        close(origin_sum + destination_sum, expected_carbon, 'Window endpoint carbon', rtol=1e-10)
        self.audits.append(dict(year=self.spec['year'], method=state['method'], source_begin=begin,
                               cross_country_assignments=count, transmission_energy_kwh=energy_sum,
                               origin_carbon_tco2=origin_sum, destination_carbon_tco2=destination_sum,
                               original_transmission_carbon_tco2=float(expected_carbon)))

    def export(self, directory):
        directory = Path(directory)
        annual_path = only(directory, 'Training_Migration_Annual_Summary_*.csv')
        country_path = only(directory, 'Training_Migration_Country_Summary_*.csv')
        route_path = directory / 'Network_Carbon_Route_Summary.csv'
        annual = keyed(rows(annual_path), ('method',))
        country = keyed(rows(country_path), ('method', 'country'))
        if set(m[0] for m in annual) != set(METHODS) or len(country) != len(self.countries) * 4:
            raise ValueError('Expected all four methods and the complete country set')
        if set(self.data) != {'linear_programming', 'SM'}:
            raise ValueError('Both JSM and SM network schedules must have been observed')
        national, routes = [], []
        for method, label in METHODS.items():
            totals = self.data.get(method, {}).get('totals')
            n = len(self.countries)
            sent_e = received_e = sent_c = received_c = np.zeros(n)
            if totals is not None:
                sent_e = .5 * totals['transmission_energy_kwh'].sum(axis=(0, 2))
                received_e = .5 * totals['transmission_energy_kwh'].sum(axis=(0, 1))
                sent_c = totals['origin_carbon_tco2'].sum(axis=(0, 2))
                received_c = totals['destination_carbon_tco2'].sum(axis=(0, 1))
                for k, o, d in np.argwhere(totals['input_gb'] > 0):
                    if o == d:
                        continue
                    record = dict(year=self.spec['year'], scenario='Base', grid_policy='CP',
                                  governance=self.spec['governance'], method=method, method_label=label,
                                  task_type=self.data[method]['tasks'][k], origin=self.countries[o],
                                  destination=self.countries[d])
                    record.update({key: float(value[k, o, d]) for key, value in totals.items()})
                    routes.append(record)
            for i, name in enumerate(self.countries):
                r = country[(method, name)]
                li = country[('local_immediate_training_overflow_constrained', name)]
                baseline, facility = float(li['optimized_carbon_tco2']), float(r['optimized_carbon_tco2'])
                close(baseline, r['baseline_carbon_tco2'], f'{method}/{name}/LI baseline')
                if baseline <= 0:
                    raise ValueError('Nonpositive country LI carbon requires an explicit undefined-rate convention')
                network = float(sent_c[i] + received_c[i])
                total, net = facility + network, baseline - facility - network
                national.append(dict(year=self.spec['year'], scenario='Base', grid_policy='CP',
                    governance=self.spec['governance'], reference_year=2025, alpha=.1, beta=1.,
                    method=method, method_label=label, country=name,
                    baseline_facility_carbon_tco2=baseline, baseline_transmission_carbon_tco2=0.,
                    optimized_facility_carbon_tco2=facility, facility_carbon_reduction_tco2=baseline-facility,
                    origin_network_energy_kwh=float(sent_e[i]), destination_network_energy_kwh=float(received_e[i]),
                    transmission_energy_kwh=float(sent_e[i]+received_e[i]),
                    origin_network_carbon_tco2=float(sent_c[i]), destination_network_carbon_tco2=float(received_c[i]),
                    transmission_carbon_tco2=network, optimized_total_carbon_tco2=total,
                    net_carbon_reduction_tco2=net, net_carbon_reduction_pct=100*net/baseline))
            selected = [r for r in national if r['method'] == method]
            for key in ('transmission_energy_kwh', 'transmission_carbon_tco2',
                        'optimized_total_carbon_tco2', 'net_carbon_reduction_tco2'):
                close(sum(r[key] for r in selected), annual[(method,)][key], f'{method}/country sum/{key}')
        original_routes = keyed(rows(route_path), ('method', 'task_type', 'origin', 'destination'))
        exported_routes = keyed(routes, ('method', 'task_type', 'origin', 'destination'))
        if set(original_routes) != set(exported_routes):
            raise ValueError('Exported route set differs from original route accounting')
        for key, r in exported_routes.items():
            for field in ('input_gb', 'transmission_energy_kwh', 'transmission_carbon_tco2'):
                close(r[field], original_routes[key][field], f'{key}/{field}')
            close(r['origin_carbon_tco2']+r['destination_carbon_tco2'], r['transmission_carbon_tco2'], f'{key}/endpoints')
        output_names = ('Fig6_Country_Net_Carbon.csv', 'Fig6_Route_Carbon_Decomposition.csv', 'Fig6_Endpoint_Window_Audit.csv')
        for name, records in zip(output_names, (national, routes, self.audits)):
            write_csv(directory / name, records)
        hours = {v['hours'] for v in self.data.values()}
        if len(hours) != 1:
            raise ValueError('JSM and SM use different horizons')
        hours = hours.pop()
        artifacts = [annual_path, country_path, route_path,
                     only(directory, 'Flexible_Migration_Flow_Summary_*.csv'),
                     *(directory / n for n in output_names)]
        write_json(directory / 'Fig6_Accounting_Checks.json', dict(protocol=PROTOCOL, status='passed',
            case_id=self.spec['run_id'], evaluated_hours=hours, annual=hours==8760,
            country_rows=len(national), route_rows=len(routes), window_rows=len(self.audits),
            percent_storage='100 * net reduction / same-country LI carbon; 7 means 7 percent',
            carbon_unit='tCO2, unchanged from original direct-carbon accounting', electricity_unit='kWh',
            allocation='half of electricity at each endpoint, multiplied by that endpoint release-hour CI',
            solver_inputs_unchanged=True, launcher_sha256=sha(self.launcher),
            files={p.name: sha(p) for p in artifacts}, checks=dict(
                assignment_endpoint_sum=True, rolling_hour_offsets=True, zero_local_WAN=True,
                route_sums=True, country_sums=True, same_country_LI_baseline=True),
            tolerances=dict(relative=RTOL, absolute_original_units=ATOL)))


class ReferenceResults:
    """Read original main-study directories/ZIPs without extraction or modification."""
    def __init__(self, location):
        self.location = Path(location).expanduser().resolve()

    def read(self, case_id, filename):
        location = self.location
        if location.is_dir():
            for root in (location / '180组主实验设置', location):
                for base in (root / 'cases' / case_id / 'on/light/all_methods',
                             root / case_id / 'on/light/all_methods'):
                    path = base / filename
                    if path.is_file():
                        return path.read_bytes(), str(path)
            archives = []
            for root in (location, location / 'JS_network_carbon_timezone'):
                for pattern in ('180组主实验设置.zip', 'main180_reference2025_alpha01_24h_joint_eff11*.zip',
                                'alpha4_reference_years_24h_joint_eff11*.zip'):
                    archives.extend(root.glob(pattern))
        elif location.is_file() and location.suffix.lower() == '.zip':
            archives = [location]
        else:
            return None
        found = []
        for path in sorted(set(archives)):
            with zipfile.ZipFile(path) as archive:
                suffix = f'/cases/{case_id}/on/light/all_methods/{filename}'
                for name in archive.namelist():
                    if not ('/' + name).endswith(suffix):
                        continue
                    if '/alpha_' in name and '/alpha_0.1/reference_2025/' not in name:
                        continue
                    if '/reference_' in name and '/reference_2025/' not in name:
                        continue
                    found.append((archive.read(name), f'{path}!{name}'))
        if not found:
            return None
        if len({hashlib.sha256(content).hexdigest() for content, _ in found}) != 1:
            raise ValueError(f'Ambiguous original reference results for {case_id}/{filename}')
        return found[0]


def verify_receipt(directory, launcher):
    directory = Path(directory)
    report = json.loads((directory / 'Fig6_Accounting_Checks.json').read_text(encoding='utf-8'))
    if report.get('protocol') != PROTOCOL or report.get('status') != 'passed' or report['launcher_sha256'] != sha(launcher):
        raise ValueError('Fig6 accounting receipt belongs to a different or unsuccessful launcher')
    for name, digest in report['files'].items():
        if Path(name).name != name or sha(directory / name) != digest:
            raise ValueError(f'Fig6 output missing/modified: {name}')
    return report


def compare_reference(directory, reference, launcher):
    directory = Path(directory)
    receipt = verify_receipt(directory, launcher)
    report = dict(protocol=PROTOCOL, case_id=receipt['case_id'], status='pending',
                  annual=receipt['annual'], ready_for_original_fig6=False, compared_values=0,
                  reference_location=str(reference.location), files=[], differences=[])
    if not receipt['annual']:
        report['status'] = 'debug_not_comparable_to_annual'
    else:
        specifications = [
            (only(directory, 'Training_Migration_Annual_Summary_*.csv'), ('method',),
             ('baseline_carbon_tco2','optimized_carbon_tco2','transmission_energy_kwh','transmission_carbon_tco2',
              'optimized_total_carbon_tco2','net_carbon_reduction_tco2','baseline_facility_energy_mwh',
              'optimized_facility_energy_mwh','migrated_training_gpu_hours','migrated_offline_inference_gpu_hours')),
            (only(directory, 'Training_Migration_Country_Summary_*.csv'), ('method','country'),
             ('baseline_carbon_tco2','optimized_carbon_tco2','baseline_facility_energy_mwh','optimized_facility_energy_mwh')),
            (directory / 'Network_Carbon_Route_Summary.csv', ('method','task_type','origin','destination'),
             ('input_gb','transmission_energy_kwh','transmission_carbon_tco2')),
            (only(directory, 'Flexible_Migration_Flow_Summary_*.csv'),
             ('method','movable_task_type','source_country','execution_country'), ('movable_gpu_hours',)),
        ]
        missing = []
        for path, keys, fields in specifications:
            saved = reference.read(receipt['case_id'], path.name)
            if saved is None:
                missing.append(path.name)
                continue
            content, pointer = saved
            report['files'].append(dict(file=path.name, original_source=pointer,
                                        original_sha256=hashlib.sha256(content).hexdigest(), rerun_sha256=sha(path)))
            old = keyed(list(csv.DictReader(io.StringIO(content.decode('utf-8-sig')))), keys)
            new = keyed(rows(path), keys)
            if set(old) != set(new):
                report['differences'].append(dict(file=path.name, issue='record_keys_differ',
                    original_only=len(set(old)-set(new)), rerun_only=len(set(new)-set(old))))
            for key in old.keys() & new.keys():
                for field in fields:
                    x, y = float(old[key][field]), float(new[key][field])
                    report['compared_values'] += 1
                    if not (math.isfinite(x) and math.isfinite(y) and math.isclose(x,y,rel_tol=RTOL,abs_tol=ATOL)):
                        if len(report['differences']) < 50:
                            report['differences'].append(dict(file=path.name, key=list(key), field=field, original=x, rerun=y))
        report['missing_reference_files'] = missing
        report['status'] = 'mismatch' if report['differences'] else 'reference_not_found' if missing else 'passed'
        report['ready_for_original_fig6'] = report['status'] == 'passed'
    write_json(directory / 'Fig6_Main180_Comparison.json', report)
    if report['status'] == 'mismatch':
        raise ValueError(f'Original main-study comparison failed for {receipt["case_id"]}; see Fig6_Main180_Comparison.json. Do not splice rerun national data into old results.')
    return report


def install_launcher(launcher, bash_executable, all_governance, reference_path):
    root = Path(launcher).resolve().parent.parent
    sys.path.insert(0, str(root))
    import supplement_experiments as experiment
    protocol = dict(protocol=PROTOCOL, launcher_sha256=sha(launcher), years=[2026,2030],
                    scenario='Base', policy='CP', reference_year=2025, alpha=.1, beta=1.,
                    training_delay_hours=24, offline_delay_hours=6, window_hours=24,
                    network_energy_decline_rate=.11, source_files_untouched=True,
                    change_scope='post-solve accounting only; all four original methods retained')
    reference = ReferenceResults(reference_path or experiment.PROJECT / 'results')
    original_make = experiment.make_job
    original_fingerprint = experiment.batch.input_fingerprint
    original_run_job = experiment.batch.run_job
    original_write = experiment.batch.write_json
    original_worker = experiment.worker

    def plan():
        specs = []
        for case in experiment.batch.build_cases('full'):
            if (case['year'] not in (2026,2030) or case['scenario'] != 'Base' or case['policy'] != 'CP'
                    or (not all_governance and case['governance'] != GT)):
                continue
            specs.append(dict(experiment.DEFAULTS, **case, experiment='FIG6', pack=1,
                              variant='main_reference', job_id=case['run_id'], reuse=None))
        return specs

    def make_job(*args, **kwargs):
        result = original_make(*args, **kwargs)
        job = result[2]
        job_file = Path(job['argv'][job['argv'].index('--job-file')+1])
        job['argv'] = [sys.executable, '-B', '-X', 'utf8', str(launcher), 'worker', '--job-file', str(job_file)]
        job['fig6_protocol'] = protocol
        job['fig6_reference_results'] = str(reference.location)
        original_write(job_file, job)
        return result

    def fingerprint(*args, **kwargs):
        value = original_fingerprint(*args, **kwargs)
        value['fig6_protocol'] = protocol
        return value

    def run_job(args, job, fingerprint, processes, **kwargs):
        directory = Path(job['output']) / 'all_methods'
        if (Path(job['output']) / 'completed.json').exists():
            verify_receipt(directory, launcher)
        status = original_run_job(args, job, fingerprint, processes, **kwargs)
        compare_reference(directory, reference, launcher)
        return status

    def write(path, value):
        if Path(path).name == 'plan.json' and isinstance(value, dict) and 'total_selected' in value:
            value = dict(value, fig6_protocol=protocol, purpose='reproduce main cases and export national net carbon')
        original_write(path, value)

    def worker(job_file):
        job = json.loads(Path(job_file).read_text(encoding='utf-8'))
        if job.get('fig6_protocol') != protocol or job['spec'] not in plan():
            raise ValueError('Worker job does not match the immutable Fig6 protocol')
        import run_network_experiments as network
        observer = EndpointObserver(job['spec'], launcher)
        observer.install(network)
        original_worker(job_file)
        directory = Path(job['output']) / 'all_methods'
        observer.export(directory)
        compare_reference(directory, ReferenceResults(job['fig6_reference_results']), launcher)

    experiment.case_plan = plan
    experiment.PACKS = {'FIG6':1}
    experiment.make_job = make_job
    experiment.batch.input_fingerprint = fingerprint
    experiment.batch.run_job = run_job
    experiment.batch.write_json = write
    experiment.worker = worker
    return experiment, protocol, reference


def main(launcher, bash_executable, argv):
    launcher = Path(launcher).resolve()
    os.environ['PYTHON_BIN'] = Path(sys.executable).as_posix()
    if argv and argv[0] == 'worker':
        p = argparse.ArgumentParser()
        p.add_argument('worker')
        p.add_argument('--job-file', type=Path, required=True)
        job_file = p.parse_args(argv).job_file
        job = json.loads(job_file.read_text(encoding='utf-8'))
        experiment, _, _ = install_launcher(launcher, bash_executable, True, job['fig6_reference_results'])
        experiment.worker(job_file)
        return 0
    front = argparse.ArgumentParser(add_help=False)
    front.add_argument('--all-governance', action='store_true')
    front.add_argument('--reference-results', type=Path)
    front.add_argument('--verify-only', action='store_true')
    front.add_argument('--out', type=Path)
    choices, remaining = front.parse_known_args(argv)
    experiment, protocol, reference = install_launcher(launcher, bash_executable, choices.all_governance, choices.reference_results)
    output = (choices.out or experiment.PROJECT / 'results/JS_network_carbon_timezone_supplement/fig6_country_net_carbon_v1').expanduser().resolve()
    if any(a in ('-h','--help') for a in remaining):
        print('Fig6: 2026 and 2030, CP/Base/GT, alpha=0.1, beta=1; all four original methods.')
        print('No existing source files or optimization equations are changed.')
        print('Default output:', output)
        print('Options: --dry-run; --prepare-only; --workers N (default 2); --case-ids ID [ID ...]')
        print('         --all-governance (6 cases); --out PATH; --reference-results PATH; --verify-only')
        print('         --profiles PATH OR --workload-cache-dir PATH; --workload-path PATH')
        print('         --carbon-dataset-dir PATH; --memory-budget-gb N; --memory-reserve-gib N')
        print('         --smoke-hours N (1..168; debug directory, never annual evidence)')
        print('Reference PATH: consolidated main180 folder or results folder containing the original main ZIPs.')
        print('Primary output: cases/<case>/all_methods/Fig6_Country_Net_Carbon.csv')
        print('net_carbon_reduction_pct is already in percent units (7 means 7%).')
        print('Fig6_Accounting_Checks.json must pass. For replacement of original Fig6,')
        print('Fig6_Main180_Comparison.json must also have ready_for_original_fig6=true.')
        print('Missing reference files do not invalidate accounting, but leave original-result comparison pending.')
        return 0
    if choices.verify_only:
        receipts = list(output.glob('cases/*/all_methods/Fig6_Accounting_Checks.json'))
        if not receipts:
            raise ValueError('No Fig6 outputs found in --out (use the debug_Nh subdirectory for debug checks)')
        reports = [compare_reference(p.parent, reference, launcher) for p in receipts]
        print(json.dumps([dict(case_id=r['case_id'],status=r['status'],ready=r['ready_for_original_fig6']) for r in reports], indent=2))
        return 0 if all(r['ready_for_original_fig6'] for r in reports) else 2
    forbidden = ('--pack','--experiments','--additional-only','--original-only')
    if any(a.split('=',1)[0] in forbidden for a in remaining):
        raise ValueError('This launcher fixes its case plan; select --case-ids or --all-governance')
    protected = [experiment.PROJECT / 'results/180组主实验设置',
                 experiment.PROJECT / 'results/补充实验结果分析',
                 experiment.PROJECT / 'results/JS_network_carbon_timezone']
    if any(output == p.resolve() or output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in protected):
        raise ValueError('Use a dedicated Fig6 output directory outside preserved experiment results')
    marker = output / 'fig6_launcher_protocol.json'
    if output.exists() and any(output.iterdir()) and not marker.exists():
        raise ValueError('Existing output is not a Fig6 directory; choose a new --out')
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Launcher/settings changed; use a new --out directory')
    write_json(marker, protocol)
    print('Fig6 observer: unchanged schedules; separate endpoint carbon; reference:', reference.location, flush=True)
    sys.argv = [experiment.__file__, '--workers','2','--out',str(output), *remaining]
    result = experiment.main()
    print('Outputs:', output, flush=True)
    print('Before plotting, require passed accounting and a passed original-result comparison for each case.', flush=True)
    return result


if __name__ == '__main__':
    try:
        sys.exit(main(__file__, None, sys.argv[1:]))
    except KeyboardInterrupt:
        print('Interrupted. Re-run the same command to resume verified cases.', file=sys.stderr)
        sys.exit(130)
