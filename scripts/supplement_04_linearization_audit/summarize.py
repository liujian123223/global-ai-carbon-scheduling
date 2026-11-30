"""Collect successful audit rows and explicitly list incomplete cases."""
import csv
import json
import math
from pathlib import Path
from accounting import write_csv


def compare_reference(root, reference):
    canonical=lambda name: 'SM' if name=='spatial_asap' else name
    def read(path):
        with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    baseline={}
    for path in Path(reference).rglob('Training_Migration_Annual_Summary_*.csv'):
        for row in read(path):
            # Same-case parent names are the authoritative 180-grid identifiers.
            case=next((part for part in path.parts if part.startswith('2030_')),None)
            if case is None: continue
            key=case,canonical(row['method'])
            if key in baseline and baseline[key]!=row:
                raise ValueError('Ambiguous original results: '+str(key))
            baseline[key]=row
    comparisons=[];missing=[]
    fields=('optimized_total_carbon_tco2','net_carbon_reduction_tco2','transmission_carbon_tco2')
    for path in (root/'cases').glob('*/on/*/Training_Migration_Annual_Summary_hourly.csv'):
        case=path.relative_to(root/'cases').parts[0]
        for row in read(path):
            old=baseline.get((case,canonical(row['method'])))
            if old is None:
                missing.append(case+'/'+row['method']);continue
            for key in fields:
                x,y=float(row[key]),float(old[key])
                comparisons.append(dict(case=case,method=row['method'],metric=key,
                    current=x,original=y,difference=x-y,
                    matched=math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-4)))
    write_csv(root/'Original_Result_Consistency.csv',comparisons)
    state=dict(compared_metrics=len(comparisons),missing=missing,
               all_matched=bool(comparisons) and not missing and all(r['matched'] for r in comparisons))
    (root/'original_result_consistency.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    return state['all_matched']


def summarize(root, reference=None):
    root=Path(root)
    plan=json.loads((root/'linearization_design.json').read_text(encoding='utf-8'))
    rows=[]; complete=[]
    for file in sorted((root/'cases').rglob('Linearization_Annual_Audit.csv')):
        with file.open(encoding='utf-8-sig',newline='') as f: part=list(csv.DictReader(f))
        if len(part)!=3: continue
        case=file.relative_to(root/'cases').parts[0]
        for row in part: rows.append(dict(case=case,**row))
        complete.append(case)
    write_csv(root/'Linearization_Comparison.csv',rows)
    report=dict(expected_cases=plan['cases'],completed_cases=len(complete),case_ids=complete,
                complete=len(complete)==plan['cases'],interpretation='Estimate discrepancy; not nonlinear optimality loss')
    (root/'audit_completion.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'[linearization] {len(complete)}/{plan["cases"]} cases audited. Results: {root}',flush=True)
    consistent=compare_reference(root,reference) if reference else True
    return 0 if report['complete'] and consistent else 1
