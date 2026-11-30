"""Small read-only network summaries; no solver or scheduling decisions here."""
from datetime import datetime
import numpy as np
import pandas as pd
from method_registry import METHODS


def archive_previous_summaries(output):
    """Never present a previous successful summary as the result of a failed rerun."""
    for name in ('Network_Transfer_Impact_Summary.csv', 'Network_Country_Utilization_Summary.csv'):
        previous = output / name
        if previous.exists():
            previous.rename(previous.with_name(name + f'.previous_{datetime.now():%Y%m%d_%H%M%S_%f}'))


def _mean(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else float('nan')


def method_metadata(context, original_args, alpha, beta, hours):
    # Standard runner prefix: '<scenario, possibly with spaces> <year> <method>'.
    prefix, _, method = context.rpartition(' ')
    scenario, _, year = prefix.rpartition(' ')
    if not year.isdigit():
        scenario, year, method = '', None, context
    else:
        year = int(year)
    labels = {value: label for label, value in METHODS.items()}
    return dict(scenario=scenario, year=year, grid_policy=getattr(original_args, 'policy', ''),
        governance=getattr(original_args, 'azure_transmission_policy', ''), method=method,
        method_label=labels.get(method, method), method_context=context,
        transmission_delay='on', alpha=float(alpha), beta=float(beta), evaluated_hours=int(hours))


class NetworkSummary:
    """Accumulate moments, not annual per-assignment tables.

    Delay means use scheduled GPU-equivalent work. Conditional remote means are
    undefined (NaN) when remote work is zero. Country utilization uses the SAME
    full-hour reserved-port series as the scheduler; actual bytes are separate.
    """
    def __init__(self, task_types, countries, propagation_h, gpu_id):
        self.task_types, self.countries = tuple(task_types), tuple(countries)
        self.propagation_h, self.gpu_id = np.asarray(propagation_h), gpu_id
        self.moments = {key: np.zeros(len(task_types)) for key in (
            'scheduled_work', 'remote_work', 'input_gb', 'hour_delay', 'start_delay',
            'remote_ready', 'remote_propagation', 'remote_transfer', 'remote_wait', 'remote_start')}
        self.sent_gb = np.zeros(len(countries))
        self.received_gb = np.zeros(len(countries))

    def add_window(self, source, result):
        self.sent_gb += np.sum(result['out_gb'], axis=1)
        self.received_gb += np.sum(result['in_gb'], axis=1)
        frame = result['schedule']
        if frame.empty:
            return
        task = frame['movable_type_id'].to_numpy(dtype=int)
        origin = frame['source_country_id'].to_numpy(dtype=int)
        destination = frame['execution_country_id'].to_numpy(dtype=int)
        release = frame['source_hour'].to_numpy(dtype=int)
        share = frame['share'].to_numpy(dtype=float)
        work = source[task, origin, self.gpu_id, release] * share
        ready = frame['input_complete_h'].to_numpy(dtype=float)
        start = frame['execution_start_h'].to_numpy(dtype=float)
        hour = frame['execution_hour'].to_numpy(dtype=float)
        cross = origin != destination
        remote = work * cross
        lag = np.where(cross, self.propagation_h[origin, destination], 0.)
        measures = dict(scheduled_work=work, remote_work=remote,
            input_gb=frame['input_gb'].to_numpy(dtype=float),
            hour_delay=work * (hour - release), start_delay=work * (start - release),
            remote_ready=remote * np.maximum(ready - release, 0.),
            remote_propagation=remote * lag,
            remote_transfer=remote * np.maximum(ready - release - lag, 0.),
            remote_wait=remote * np.maximum(start - ready, 0.),
            remote_start=remote * (start - release))
        for key, values in measures.items():
            self.moments[key] += np.bincount(task, weights=values, minlength=len(self.task_types))

    def transfer_rows(self, metadata, source_gpu_hours):
        rows = []
        m = self.moments
        for task, name in enumerate(self.task_types):
            all_work, remote_work = m['scheduled_work'][task], m['remote_work'][task]
            rows.append(dict(**metadata, movable_task_type=name,
                source_gpu_eq_h=float(source_gpu_hours[task]), scheduled_gpu_eq_h=float(all_work),
                cross_country_gpu_eq_h=float(remote_work),
                cross_country_share_of_scheduled=_mean(remote_work, all_work),
                input_transferred_gb=float(m['input_gb'][task]),
                all_mean_execution_hour_delay_h=_mean(m['hour_delay'][task], all_work),
                all_mean_execution_start_delay_h=_mean(m['start_delay'][task], all_work),
                remote_mean_input_ready_delay_h=_mean(m['remote_ready'][task], remote_work),
                remote_mean_propagation_delay_h=_mean(m['remote_propagation'][task], remote_work),
                remote_mean_data_transfer_duration_h=_mean(m['remote_transfer'][task], remote_work),
                remote_mean_post_ready_wait_h=_mean(m['remote_wait'][task], remote_work),
                remote_mean_execution_start_delay_h=_mean(m['remote_start'][task], remote_work),
                delay_weight='scheduled_GPU_eq_h', byte_unit='decimal_GB', status='completed'))
        return rows

    def country_rows(self, metadata, reserved_out, reserved_in, budget_out, budget_in):
        rows = []
        hours = metadata['evaluated_hours']
        for country, name in enumerate(self.countries):
            row = dict(**metadata, country=name, input_sent_gb=float(self.sent_gb[country]),
                input_received_gb=float(self.received_gb[country]), status='completed')
            for direction, reserved, budget, actual in (
                    ('out', reserved_out, budget_out, self.sent_gb),
                    ('in', reserved_in, budget_in, self.received_gb)):
                capacity = float(budget[country])
                if capacity > 0:
                    utilization = reserved[country] / capacity  # one-hour slots
                    mean = float(np.mean(utilization))
                    p95 = float(np.percentile(utilization, 95))
                    peak = float(np.max(utilization, initial=0.))
                    near_limit = float(np.mean(utilization >= 1 - 1e-7))
                    actual_mean = float(actual[country] / (capacity * hours))
                else:
                    mean = p95 = peak = near_limit = actual_mean = float('nan')
                row.update({direction + '_budget_gb_per_hour': capacity,
                    direction + '_reserved_utilization_mean': mean,
                    direction + '_reserved_utilization_p95': p95,
                    direction + '_reserved_utilization_peak': peak,
                    direction + '_near_limit_hour_fraction': near_limit,
                    direction + '_actual_byte_utilization_mean': actual_mean})
            row.update(utilization_unit='fraction', reservation_rule='full_rate_in_overlapping_hours',
                       near_limit_tolerance=1e-7, byte_unit='decimal_GB')
            rows.append(row)
        return rows


def save_summaries(output, transfer_rows, country_rows):
    if transfer_rows:
        pd.DataFrame(transfer_rows).to_csv(output / 'Network_Transfer_Impact_Summary.csv', index=False)
    if country_rows:
        pd.DataFrame(country_rows).to_csv(output / 'Network_Country_Utilization_Summary.csv', index=False)
