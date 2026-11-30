"""Collect verified PUE outputs; retain unfavorable and null results equally."""
import csv
import json
import math
from pathlib import Path

import run_batch as batch
from method_registry import METHODS


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def one(directory, pattern):
    paths = list(directory.glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f'Expected one {pattern}, found {len(paths)}')
    return paths[0]


def summarize(out):
    out = Path(out)
    plan = json.loads((out/'plan.json').read_text(encoding='utf-8'))
    fingerprint = json.loads((out/'input_manifest.json').read_text(encoding='utf-8'))
    parameters = json.loads((out/'pue_parameters.json').read_text(encoding='utf-8'))
    collected, metrics, statuses, audits = [], [], [], {}
    details = {name: [] for name in ('country_emissions', 'system_power', 'country_power', 'migration_flows')}
    patterns = dict(country_emissions='Training_Migration_Country_Summary_*.csv',
        system_power='Training_Migration_System_Ramping_Summary_*.csv',
        country_power='Training_Migration_Country_Ramping_Summary_*.csv',
        migration_flows='Flexible_Migration_Flow_Summary_*.csv')
    aliases = {value: key for key, value in METHODS.items()}
    for job in plan['cases']:
        path = Path(job['output'])
        try:
            complete = json.loads((path/'completed.json').read_text(encoding='utf-8'))
            if complete['signature'] != batch.signature(dict(argv=job['argv'], inputs=fingerprint)):
                raise ValueError('Completion does not match the prepared input/command signature')
            summary = path/complete['summary_file']
            if batch.sha256(summary) != complete['summary_sha256']:
                raise ValueError('Summary checksum differs')
            child = path/'all_methods'
            artifacts = json.loads((path/'artifacts.json').read_text(encoding='utf-8'))
            for name, digest in artifacts.items():
                if batch.sha256(child/name) != digest:
                    raise ValueError('Detailed result checksum differs: '+name)
            audit = json.loads((child/'pue_run_audit.json').read_text(encoding='utf-8'))
            source = parameters['scenarios'][job['scenario']]
            if (audit['variant'] != job['pue_variant'] or not audit['baseline_load_verified'] or
                audit['baseline_load_sha256'] != source['baseline_load_sha256'] or
                audit['resource_capacity_sha256'] != source['resource_capacity_sha256'] or
                audit['selected_pue'] != source['pue'][job['pue_variant']]):
                raise ValueError('PUE/workload/capacity audit differs from the prepared design')
            rows = read_csv(summary)
            if len(rows) != 4 or {r['method'] for r in rows} != set(METHODS.values()):
                raise ValueError('Missing or duplicate method')
            for row in rows:
                if float(row['solver_status']) != 0:
                    raise ValueError('Nonzero solver status')
                facility = float(row['optimized_carbon_tco2'])
                network = float(row['transmission_carbon_tco2'])
                total = float(row['optimized_total_carbon_tco2'])
                baseline = float(row['baseline_total_carbon_tco2'])
                net = float(row['net_carbon_reduction_tco2'])
                if not all(math.isfinite(x) for x in (facility, network, total, baseline, net)):
                    raise ValueError('Nonfinite carbon result')
                if not math.isclose(total, facility+network, rel_tol=1e-10, abs_tol=1e-6):
                    raise ValueError('Facility plus transmission emissions do not equal total')
                if not math.isclose(net, baseline-total, rel_tol=1e-10, abs_tol=1e-6):
                    raise ValueError('Net reduction does not equal matched baseline minus total')
            detailed = {key: read_csv(one(child, pattern)) for key, pattern in patterns.items()}
            if any(len(detailed[key]) != expected for key, expected in
                   [('country_emissions', 96), ('system_power', 4), ('country_power', 96)]):
                raise ValueError('Incomplete country/system result table')
            meta = dict(run_id=job['run_id'], pue_variant=job['pue_variant'], policy=job['policy'],
                governance=job['governance'], evaluated_hours=plan['hours'], short_debug_run=plan['short_debug_run'])
            collected.extend({**meta, **row} for row in rows)
            audits[(job['run_id'], job['pue_variant'])] = audit
            for key, table in detailed.items():
                details[key].extend({**meta, **row} for row in table)
            for row in rows:
                metrics.append(dict(**meta, method=aliases[row['method']],
                    baseline_total_emissions_mt=float(row['baseline_total_carbon_tco2'])/1e6,
                    facility_emissions_mt=float(row['optimized_carbon_tco2'])/1e6,
                    transmission_emissions_mt=float(row['transmission_carbon_tco2'])/1e6,
                    total_emissions_mt=float(row['optimized_total_carbon_tco2'])/1e6,
                    net_reduction_mt=float(row['net_carbon_reduction_tco2'])/1e6,
                    net_reduction_percent=float(row['net_carbon_reduction_pct'])*100,
                    facility_energy_twh=float(row['optimized_facility_energy_mwh'])/1e6,
                    facility_energy_saving_percent=(1-float(row['optimized_facility_energy_mwh'])/
                        float(row['baseline_facility_energy_mwh']))*100,
                    migrated_flexible_workload_percent=float(row['migrated_flexible_workload_share_pct'])))
            statuses.append(dict(job_id=job['job_id'], status='verified'))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            statuses.append(dict(job_id=job['job_id'], status='missing_or_invalid', reason=str(exc)))
    paired = []
    reference = {(row['run_id'], row['method']): row for row in metrics if row['pue_variant'] == 'reference'}
    for row in metrics:
        if row['pue_variant'] == 'reference' or (row['run_id'], row['method']) not in reference:
            continue
        original = reference[(row['run_id'], row['method'])]
        paired.append(dict(run_id=row['run_id'], policy=row['policy'], governance=row['governance'],
            method=row['method'], pue_variant=row['pue_variant'], evaluated_hours=row['evaluated_hours'],
            net_reduction_delta_mt=row['net_reduction_mt']-original['net_reduction_mt'],
            net_reduction_delta_percentage_points=row['net_reduction_percent']-original['net_reduction_percent'],
            facility_energy_delta_twh=row['facility_energy_twh']-original['facility_energy_twh'],
            migrated_workload_delta_percentage_points=row['migrated_flexible_workload_percent']-
                original['migrated_flexible_workload_percent']))
    violations = []
    if plan['hours'] == 8760:
        for (run_id, variant), audit in audits.items():
            ref = audits.get((run_id, 'reference'))
            if variant == 'uniform' and ref and not math.isclose(audit['actual_li_facility_energy_mwh'],
                    ref['actual_li_facility_energy_mwh'], rel_tol=1e-10, abs_tol=1e-5):
                violations.append(run_id+': uniform PUE failed annual LI facility-energy equality')
    destination = out/'summary'
    destination.mkdir(exist_ok=True)
    for name, rows in dict(annual_raw=collected, key_metrics=metrics, paired_changes=paired, **details).items():
        write_csv(destination/(name+'.csv'), rows)
    good = sum(row['status'] == 'verified' for row in statuses)
    report = dict(complete=good == len(plan['cases']) and not violations, verified_jobs=good,
        expected_jobs=len(plan['cases']), method_rows=len(metrics), evaluated_hours=plan['hours'],
        short_debug_run=plan['short_debug_run'], uniform_energy_violations=violations, jobs=statuses,
        interpretation='Each net reduction uses its own matched PUE baseline. Country emissions cover facilities only. '
                       'Smoke results are diagnostic prefixes, not annual estimates. No strategy ranking is enforced.')
    batch.write_json(destination/'validation.json', report)
    batch.log(f'Verified {good}/{len(plan["cases"])} PUE jobs; {len(metrics)} method rows. Summary: {destination}')
    return int(not report['complete'])
