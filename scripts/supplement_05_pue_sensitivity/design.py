"""PUE counterfactual definitions; no optimization and no workload changes."""
import json
import math
from pathlib import Path

VERSION = 'pue_2030_fixed_workload_capacity_v1'
VARIANTS = ('reference', 'uniform', 'regional')
SOURCE = Path(__file__).with_name('iea_regional_pue.json')


def load_source(path=SOURCE):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    mapping = {}
    for region, countries in data['countries_by_region'].items():
        if region not in data['base_regional_pue']:
            raise ValueError(f'Missing regional PUE: {region}')
        for country in countries:
            if country in mapping:
                raise ValueError(f'Duplicate country: {country}')
            mapping[country] = region
    if len(mapping) != 24 or data['year'] != 2030:
        raise ValueError('This design requires the 24-country 2030 source table')
    data['country_region'] = mapping
    return data


def regional_values(countries, scenario, source):
    if set(countries) != set(source['country_region']) or len(countries) != 24:
        raise ValueError('Country coverage differs from the 24-country experiment')
    if scenario != 'Base':
        raise ValueError('Only directly reported IEA 2030 Base regional PUE is authorized')
    result = [source['base_regional_pue'][source['country_region'][c]] for c in countries]
    if any(not math.isfinite(x) or x < 1 for x in result):
        raise ValueError('Invalid regional PUE')
    return result


def uniform_value(reference, annual_li_it_mwh):
    if len(reference) != len(annual_li_it_mwh) or not reference:
        raise ValueError('PUE and IT-energy dimensions differ')
    if any(not math.isfinite(float(p)) or p < 1 for p in reference):
        raise ValueError('PUE must be finite and at least one')
    if any(not math.isfinite(float(e)) or e < 0 for e in annual_li_it_mwh):
        raise ValueError('IT energy must be finite and nonnegative')
    total = math.fsum(annual_li_it_mwh)
    if total <= 0:
        raise ValueError('LI annual IT energy must be positive')
    return math.fsum(p * e for p, e in zip(reference, annual_li_it_mwh)) / total


def select_cases(batch, scope):
    if scope not in ('base3', 'base9'):
        raise ValueError('Unknown scope')
    return [c for c in batch.build_cases('full') if c['year'] == 2030 and c['scenario'] == 'Base' and
            (scope == 'base9' or c['policy'] == 'CP')]

