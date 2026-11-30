"""Read-only accounting of each original rolling decision, not a new optimizer.

For window b, use its ACTUAL frozen LP coefficients g_b for both the source
placement S_b and selected placement X_b. Estimated savings are
g_b*(S_b-X_b)-WAN_b. Recalculate the same before/after physical hourly states
with the full power model. These actual changes telescope from LI to the final
schedule. Never subtract independently linearized annual LI/JSM objectives.
"""
import csv
import inspect
import json
import textwrap
from functools import wraps
import numpy as np


VERSION = 'same_window_reference_full_power_reconciliation_v1'


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def relative(value, denominator):
    return 100. * value / abs(denominator) if abs(denominator) > 1e-9 else None


def clone_observed(function, replacements, factory):
    """Insert only observer calls into a private in-memory function copy.

    Fail closed if an upstream source anchor changed. No on-disk model is edited,
    no solver argument, coefficient, constraint or returned value is replaced.
    """
    code = textwrap.dedent(inspect.getsource(function))
    for old, new in replacements:
        if code.count(old) != 1:
            raise RuntimeError('Audit integration anchor changed: ' + old.strip())
        code = code.replace(old, new)
    namespace = dict(function.__globals__)
    if function.__closure__:
        namespace.update(zip(function.__code__.co_freevars,
                             (c.cell_contents for c in function.__closure__)))
    namespace['_R6_FACTORY'] = factory
    exec(compile(code, '<read-only R6-2 accounting observer>', 'exec'), namespace)
    observed = namespace[function.__name__]
    closure = dict(zip(function.__code__.co_freevars,
                       (c.cell_contents for c in function.__closure__ or ())))
    @wraps(function)
    def call(*args, **kwargs):
        # SM temporarily swaps the original module's solver callback. Refresh
        # globals at CALL time so the observer preserves that routing exactly.
        namespace.update(function.__globals__)
        namespace.update(closure)
        namespace['_R6_FACTORY'] = factory
        return observed(*args, **kwargs)
    return call


class Session:
    def __init__(self, owner, data, kind):
        self.owner, self.opt, self.kind = owner, owner.runner.opt, kind
        self.method = data['progress_prefix'].rpartition(' ')[-1]
        self.fixed = data['fixed_for_optimization']
        self.source = data['source']
        self.original = data['baseline_movable_type_load']
        np.testing.assert_allclose(self.source, self.original, rtol=1e-12, atol=1e-8)
        self.it = data['country_it_mw']
        self.cap = data['resource_capacities']
        self.pue = data['pue']
        self.ci = data['hourly_emission_kg_per_mwh']
        self.config = data['hardware_config']
        self.H = self.source.shape[-1]
        self.commit = int(data['commit_hours'])
        self.rows = []
        self.baseline = self.carbon(self.fixed + self.original.sum(axis=0), slice(None))
        self.used = np.zeros(self.H, dtype=bool)

    def carbon(self, load, sl):
        result = self.opt._evaluate_country_hourly_carbon(
            country_it_mw=self.it, country_resource_load=load,
            resource_capacities=self.cap, pue=self.pue,
            hourly_emission_kg_per_mwh=self.ci[:, sl],
            hardware_config=self.config, max_resource_utilization=1.)
        return float(result['carbon_tco2'].sum())

    def observe(self, d):
        if self.kind == 'network':
            if d['steps'] != 1:
                raise ValueError('This audit preserves the manuscript 60-minute accounting grid only.')
            begin, source_end, end = d['begin'], d['source_end'], d['end']
            sl = slice(begin, end)
            src = d['local_source'].sum(axis=0)
            placed = d['loads'].sum(axis=0)
            # Capacity reservations are NOT hourly energy-accounting loads.
            physical_background = (self.fixed[:, :, sl] + d['scheduled'][:, :, :, sl].sum(axis=0)
                                   + d['future_local_reservation'][:, :, sl])
            cost = d['costs']
            expansion_base = d['base_rate']
            info = d['result']['info']
            wan = float(info['transmission_carbon_tco2'])
            recorded_dc = float(info['dc_objective_tco2'])
        else:
            begin, source_end = d['source_start'], d['source_end']
            end = min(self.H, source_end + int(np.max(d['delay_hours_by_type'])))
            sl = slice(begin, end)
            src = d['local_source'][:, :, :, sl].sum(axis=0)
            placed = d['window_load'][:, :, :, sl].sum(axis=0)
            physical_background = (self.fixed[:, :, sl] + d['scheduled'][:, :, :, sl].sum(axis=0)
                                   + d['reservation_remaining'][:, :, sl])
            cost = d['marginal_carbon_cost'][:, :, sl]
            expansion_base = d['base_load'][:, :, sl]
            info, wan = d['info'], 0.
            recorded_dc = float(info['carbon_objective_tco2'])
        if np.any(self.used[begin:source_end]):
            raise RuntimeError('An admission window was observed twice.')
        self.used[begin:source_end] = True
        estimated_source = float(np.sum(cost * src))
        estimated_selected = float(np.sum(cost * placed))
        if not np.isclose(estimated_selected, recorded_dc, rtol=1e-9, atol=1e-7):
            raise RuntimeError('Observed costs differ from the original solver objective.')
        before = self.carbon(physical_background + src, sl)
        after = self.carbon(physical_background + placed, sl)
        estimated = estimated_source - estimated_selected - wan
        recalculated = before - after - wan
        # Direct Taylor check at the EXACT expansion point used by this LP.
        # Background constants repeat across overlapping windows: these totals
        # are window diagnostics and must never be summed into annual emissions.
        expansion_carbon = self.carbon(expansion_base, sl)
        linearized_window_total = expansion_carbon + estimated_selected + wan
        full_window_total = self.carbon(expansion_base + placed, sl) + wan
        taylor_error = linearized_window_total - full_window_total
        row = dict(method=self.method, window=begin // self.commit + 1,
            source_begin=begin, source_end=source_end, execution_end=end,
            linearized_reference_dc_tco2=estimated_source,
            linearized_selected_dc_tco2=estimated_selected,
            transmission_carbon_tco2=wan, actual_before_dc_tco2=before,
            actual_after_dc_tco2=after, estimated_net_reduction_tco2=estimated,
            recalculated_net_reduction_tco2=recalculated,
            net_reduction_estimation_error_tco2=estimated - recalculated,
            lp_expansion_base_dc_tco2=expansion_carbon,
            linearized_selected_window_total_tco2=linearized_window_total,
            full_selected_window_total_at_lp_base_tco2=full_window_total,
            window_linearization_error_tco2=taylor_error,
            window_relative_linearization_error_pct=relative(taylor_error,full_window_total),
            window_relative_incremental_emission_error_pct=relative(taylor_error,full_window_total-expansion_carbon),
            terminal_fallback='fallback' in str(info.get('message', '')).lower())
        self.rows.append(row)
        self.owner.windows.append(row)
        # Flush small rows, never raw traces, NPZs or detailed assignments.
        p = self.owner.output / 'Linearization_Window_Audit.csv'
        with p.open('a', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)
        if row['window'] == 1 or row['window'] % 30 == 0 or source_end == self.H:
            print(f'[linearization][{self.method}] {row["window"]}/{(self.H+self.commit-1)//self.commit} '
                  f'window discrepancy={estimated-recalculated:.6g} t; '
                  f'fallback={row["terminal_fallback"]}', flush=True)

    def finish(self, scheduled):
        active = np.any(self.source > 1e-12, axis=(0, 1, 2))
        if np.any(active & ~self.used):
            raise RuntimeError('Audit missed nonempty admission hours.')
        final_dc = self.carbon(self.fixed + scheduled.sum(axis=0), slice(None))
        wan = sum(r['transmission_carbon_tco2'] for r in self.rows)
        actual = self.baseline - final_dc - wan
        accumulated = sum(r['recalculated_net_reduction_tco2'] for r in self.rows)
        if not np.isclose(actual, accumulated, rtol=1e-9, atol=1e-5):
            raise RuntimeError('Window accounting does not telescope to final annual emissions.')
        estimated = sum(r['estimated_net_reduction_tco2'] for r in self.rows)
        errors = np.array([r['net_reduction_estimation_error_tco2'] for r in self.rows])
        taylor = np.array([r['window_linearization_error_tco2'] for r in self.rows])
        taylor_pct = [abs(r['window_relative_linearization_error_pct']) for r in self.rows
                      if r['window_relative_linearization_error_pct'] is not None]
        incremental_pct = [abs(r['window_relative_incremental_emission_error_pct']) for r in self.rows
                           if r['window_relative_incremental_emission_error_pct'] is not None]
        self.owner.methods.append(dict(method=self.method, audited_windows=len(self.rows),
            fallback_windows=sum(r['terminal_fallback'] for r in self.rows),
            baseline_total_carbon_tco2=self.baseline,
            estimated_total_carbon_tco2=self.baseline-estimated,
            recalculated_total_carbon_tco2=final_dc+wan,
            estimated_net_reduction_tco2=estimated, recalculated_net_reduction_tco2=actual,
            net_reduction_estimation_error_tco2=estimated-actual,
            relative_net_reduction_error_pct=relative(estimated-actual, actual),
            relative_total_carbon_error_pct=relative(actual-estimated, final_dc+wan),
            mean_absolute_window_error_tco2=float(np.mean(abs(errors))) if errors.size else 0.,
            max_absolute_window_error_tco2=float(np.max(abs(errors), initial=0.)),
            sum_absolute_window_error_tco2=float(np.sum(abs(errors))),
            mean_absolute_same_base_linearization_error_tco2=float(np.mean(abs(taylor))) if taylor.size else 0.,
            max_absolute_same_base_linearization_error_tco2=float(np.max(abs(taylor),initial=0.)),
            mean_absolute_same_base_linearization_error_pct=float(np.mean(taylor_pct)) if taylor_pct else None,
            max_absolute_same_base_linearization_error_pct=max(taylor_pct,default=None),
            mean_absolute_incremental_emission_error_pct=float(np.mean(incremental_pct)) if incremental_pct else None,
            max_absolute_incremental_emission_error_pct=max(incremental_pct,default=None),
            telescoping_error_tco2=accumulated-actual,
            transmission_carbon_tco2=wan))


class Audit:
    def __init__(self, runner, output):
        self.runner, self.output = runner, output
        self.windows, self.methods = [], []

    def local(self, function):
        return clone_observed(function, [
            ('    scheduled = np.zeros_like(source)\n',
             '    scheduled = np.zeros_like(source)\n    _r6 = _R6_FACTORY(locals())\n'),
            ('        scheduled += window_load\n',
             '        _r6.observe(dict(globals(), **locals()))\n        scheduled += window_load\n'),
            ('    return scheduled, schedule, {\n',
             '    _r6.finish(scheduled)\n    return scheduled, schedule, {\n')],
             lambda d: Session(self, d, 'local'))

    def network(self, function):
        return clone_observed(function, [
            ('    scheduled = np.zeros_like(source)\n',
             '    scheduled = np.zeros_like(source)\n    _r6 = _R6_FACTORY(locals())\n'),
            ('        scheduled[:, :, :, begin:end] += loads.reshape',
             '        _r6.observe(dict(globals(), **locals()))\n        scheduled[:, :, :, begin:end] += loads.reshape'),
            ('    return scheduled, frame if return_schedule else runner._empty_flexible_schedule(), dict(',
             '    _r6.finish(scheduled)\n    return scheduled, frame if return_schedule else runner._empty_flexible_schedule(), dict(')],
             lambda d: Session(self, d, 'network'))

    def finalize(self, annual):
        expected = {'linear_programming', 'local_time_shift_lp', 'SM'}
        if len(self.methods) != 3 or {r['method'] for r in self.methods} != expected:
            raise RuntimeError('All three original optimization methods must complete their audit.')
        for result in self.methods:
            raw = next(r for r in annual if r['method'] == result['method'])
            for new, old in [('baseline_total_carbon_tco2', 'baseline_total_carbon_tco2'),
                             ('recalculated_total_carbon_tco2', 'optimized_total_carbon_tco2'),
                             ('recalculated_net_reduction_tco2', 'net_carbon_reduction_tco2')]:
                if not np.isclose(result[new], float(raw[old]), rtol=1e-9, atol=1e-4):
                    raise RuntimeError('Audit differs from original annual report: ' + result['method'] + '/' + old)
        write_csv(self.output / 'Linearization_Annual_Audit.csv', self.methods)
        (self.output / 'Linearization_Protocol.json').write_text(json.dumps(dict(
            protocol=VERSION, solver_changed=False, constraints_changed=False,
            reference='Same frozen window coefficients applied to source and selected allocation',
            final_accounting='Original hourly mean resource loads; capacity reservations are not energy loads',
            estimated_annual='LI total minus sum of within-window estimated net savings',
            direct_linearization_check='C(LP base)+g*selected+WAN versus C(LP base+selected)+WAN per window',
            overlapping_window_totals_must_not_be_summed=True,
            error_scope='Optimization estimate versus final full-model accounting, not a nonlinear optimality gap',
            incomplete_windows_dropped=False, terminal_fallbacks_retained=True,
            small_error_implies_global_optimality=False), indent=2) + '\n', encoding='utf-8')
