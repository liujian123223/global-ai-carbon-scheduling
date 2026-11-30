"""Register SM without editing any of the four established schedulers."""
import json
from pathlib import Path
import numpy as np
from method_registry import SM_METHOD
from network_sm import SM_PROTOCOL, solve_sm_window


def register_method(runner):
    if SM_METHOD in runner.MAIN_SCHEDULING_METHODS:
        return
    runner.MAIN_SCHEDULING_METHODS = (*runner.MAIN_SCHEDULING_METHODS, SM_METHOD)
    runner.COMMON_LP_BASELINES = (*runner.COMMON_LP_BASELINES, SM_METHOD)
    original_resolve = runner._resolve_protocol_methods

    def resolve(methods, protocol):
        names = list(methods or [runner.opt.LINEAR_PROGRAMMING_METHOD])
        include = SM_METHOD in names or ('all' in names and protocol == 'common_lp')
        if include and protocol != 'common_lp':
            raise ValueError('SM requires the common resource/reporting protocol')
        old = [name for name in names if name != SM_METHOD]
        selected = original_resolve(old, protocol) if old else []
        # Always append: preserve the established methods' relative execution order.
        return [*selected, SM_METHOD] if include else selected

    runner._resolve_protocol_methods = resolve


def install_sm(runner, arguments, original_args, network_globals):
    """Reuse the unchanged rolling bookkeeping, replacing only this method's solver.

    Each experiment is a separate process; its methods run sequentially. The
    temporary callback is restored in finally, including upon failure.
    """
    original_baseline = runner._solve_flexible_common_lp_baseline
    windowed = runner._solve_flexible_migration_windowed
    output = Path(original_args.output_dir)
    (output / 'SM_Protocol.json').write_text(json.dumps(SM_PROTOCOL, indent=2), encoding='utf-8')
    routing_started = False

    def dispatch(method_name, allowed_destination_mask, delay_hours_by_type, **kwargs):
        nonlocal routing_started
        if method_name != SM_METHOD:
            return original_baseline(method_name=method_name, allowed_destination_mask=allowed_destination_mask,
                                     delay_hours_by_type=delay_hours_by_type, **kwargs)
        source = kwargs['source_type_country_load']
        commit = kwargs['commit_hours']
        beginnings = iter(begin for begin in range(0, source.shape[-1], commit)
                          if np.any(source[..., begin:begin + commit] > 1e-12))
        previous_solver = network_globals['solve_network_window']

        def sm_solver(*args, **options):
            nonlocal routing_started
            begin = next(beginnings)
            result = solve_sm_window(*args, **options)
            routes = result.pop('routes')
            if not routes.empty:
                routes['source_hour'] += begin
                for key in ('execution_hour', 'execution_slot', 'execution_start_h', 'execution_end_h', 'input_complete_h'):
                    routes[key] += begin
                routes['method'] = kwargs.get('progress_prefix', SM_METHOD)
                # Disabled by request: routes.to_csv(output / 'SM_Routing.csv', ...)
                # Failure evidence is saved by the common window wrapper instead.
                routing_started = True
            return result

        network_globals['solve_network_window'] = sm_solver
        try:
            load, schedule, info = windowed(allowed_destination_mask=allowed_destination_mask,
                delay_hours_by_type=delay_hours_by_type, **kwargs)
        finally:
            network_globals['solve_network_window'] = previous_solver
        info.update(solver='scipy', solve_mode='windowed', commit_hours=commit,
                    message='SM common LP restricted to first complete-input-ready hour.',
                    sm_protocol=SM_PROTOCOL['name'])
        return load, schedule, info

    runner._solve_flexible_common_lp_baseline = dispatch
