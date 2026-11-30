import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys


def install(launcher, bash_executable):
    """Reuse the existing queue/kernels; change only this process's beta gate."""
    launcher = Path(launcher).resolve()
    addon = launcher.parent.parent
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(addon))
    import experiments as experiment

    config_path = experiment.ROOT / 'config/network_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    rates = config['reference_gb_per_hour_per_installed_gpu']
    if not all(math.isfinite(float(rates[k])) and float(rates[k]) > 0 for k in ('in', 'out')):
        raise ValueError('The reference receive/send service rates must be positive and finite')
    reference_rate = min(float(rates['in']), float(rates['out']))
    # Decimal units: 1 Gbit/s = 450 GB/h. Do not divide by a rounded 0.1711.
    target_gbps = 1.0
    target_gb_per_hour = target_gbps * 3600.0 / 8.0
    beta = target_gb_per_hour / reference_rate
    if not math.isfinite(beta) or not math.isclose(reference_rate * beta * 8 / 3600, target_gbps, rel_tol=1e-14):
        raise ValueError('Could not construct the exact 1 Gbps service multiplier')

    original_main = experiment.network.main
    original_source = inspect.getsource(original_main)
    old_gate = 'args.bandwidth_factor not in (.5, 1., 2.)'
    if original_source.count(old_gate) != 1:
        raise RuntimeError('The existing beta validation has changed; review this launcher before using it')
    new_gate = f'args.bandwidth_factor != {beta!r}'
    runtime_source = original_source.replace(old_gate, new_gate, 1)
    old_message = "Use alpha in {.05,.1,.2}, beta in {.5,1,2}, with RTT"
    if runtime_source.count(old_message) != 1:
        raise RuntimeError('The existing parameter validation message has changed')
    runtime_source = runtime_source.replace(old_message, 'Use alpha=0.1 and the exact 1 Gbps beta, with RTT', 1)
    # Preserve the original file/line locations for tracebacks. Only the beta
    # acceptance expression and its message change; all model code is retained.
    compiled_source = '\n' * (original_main.__code__.co_firstlineno - 1) + runtime_source
    exec(compile(compiled_source, experiment.network.__file__, 'exec'), experiment.network.__dict__)
    experiment.ALPHAS = (0.1,)
    experiment.BETAS = (beta,)
    os.environ['PYTHON_BIN'] = Path(sys.executable).as_posix()

    protocol = dict(
        protocol='alpha01_reference_service_1gbps_2030_cp_v1',
        alpha=0.1, beta=beta, reference_year=2025, simulation_year=2030, grid_policy='CP',
        reference_service_gbps=reference_rate * 8.0 / 3600.0,
        target_service_gbps=target_gbps,
        guaranteed_gb_per_hour_per_gpu=target_gb_per_hour,
        reference_endpoint_gb_per_hour_per_installed_gpu=rates,
        scaled_endpoint_gb_per_hour_per_installed_gpu={k:float(rates[k])*beta for k in ('in','out')},
        service_definition='workload-normalized reserved service for 1 GPU-equivalent hour; not a fixed 1 Gbps country-to-country link',
        beta_scales='per_GPU_reserved_service_and_both_national_endpoint_budgets',
        number_of_configurations=12, methods_per_configuration=4,
        training_delay_hours=24, offline_inference_delay_hours=6,
        transmission_objective_mode='joint', network_annual_energy_decline_rate=0.11,
        runtime_change=dict(file=str(Path(experiment.network.__file__).resolve()),
                            original_expression=old_gate, replacement_expression=new_gate,
                            original_function_sha256=hashlib.sha256(original_source.encode()).hexdigest(),
                            runtime_function_sha256=hashlib.sha256(runtime_source.encode()).hexdigest()),
        launcher=str(launcher), launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest(),
        network_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        existing_source_files_untouched=True,
    )

    original_parse = experiment.parse_args
    original_job = experiment.make_job
    original_fingerprint = experiment.batch.input_fingerprint
    original_write = experiment.batch.write_json
    legacy_output = (experiment.PROJECT / 'results/JS_network_carbon_timezone_supplement/alpha_beta2030_cp_v1').resolve()
    default_output = experiment.PROJECT / 'results/JS_network_carbon_timezone_supplement/alpha_beta2030_cp_1gbps_v1'

    def parse(argv=None):
        options, specs = original_parse(argv)
        if options.out == legacy_output or options.out.is_relative_to(legacy_output):
            raise ValueError('Use a separate output directory for the 1 Gbps addition')
        if any(s['alpha'] != 0.1 or s['beta'] != beta or s['year'] != 2030 or s['policy'] != 'CP'
               or s['reference'] != 2025 or s['training_delay'] != 24 or s['offline_delay'] != 6
               or s['objective'] != 'joint' or s['rate'] != 0.11 for s in specs):
            raise ValueError('The selected jobs do not match the fixed 1 Gbps protocol')
        return options, specs

    def make_job(*args, **kwargs):
        result = original_job(*args, **kwargs)
        job = result[2]
        job_file = Path(job['argv'][job['argv'].index('--job-file') + 1])
        # Every fresh worker enters this same launcher and receives the same
        # whitelist change, including workers restarted from commands.sh.
        job['argv'] = [sys.executable, '-B', '-X', 'utf8', str(launcher), 'worker', '--job-file', str(job_file)]
        job['one_gbps_protocol'] = protocol
        original_write(job_file, job)
        return result

    def fingerprint(*args, **kwargs):
        inputs = original_fingerprint(*args, **kwargs)
        inputs['one_gbps_protocol'] = protocol
        return inputs

    def write_json(path, value):
        if Path(path).name == 'plan.json' and isinstance(value, dict) and 'complete_design' in value:
            value = dict(value, complete_design=12, default_new_configurations=12,
                         one_gbps_protocol=protocol)
            original_write(Path(path).parent / 'one_gbps_protocol.json', protocol)
        return original_write(path, value)

    experiment.parse_args = parse
    experiment.make_job = make_job
    experiment.batch.input_fingerprint = fingerprint
    experiment.batch.write_json = write_json
    return experiment, protocol, default_output


def main(launcher, bash_executable, argv):
    experiment, protocol, default_output = install(launcher, bash_executable)
    if argv and argv[0] == 'worker':
        parser = argparse.ArgumentParser(description='Internal 1 Gbps worker')
        parser.add_argument('worker')
        parser.add_argument('--job-file', required=True)
        job_file = parser.parse_args(argv).job_file
        job = json.loads(Path(job_file).read_text(encoding='utf-8'))
        if job.get('one_gbps_protocol') != protocol:
            raise ValueError('The job was prepared with a different launcher/configuration; prepare it again')
        child = Path(job['output']) / 'all_methods'
        child.mkdir(parents=True, exist_ok=True)
        experiment.batch.write_json(child / 'one_gbps_protocol.json', protocol)
        try:
            experiment.worker(job_file)
        finally:
            manifest_path = child / 'network_run_manifest.json'
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                manifest['one_gbps_protocol'] = protocol
                experiment.batch.write_json(manifest_path, manifest)
        return 0

    if any(arg in ('-h', '--help') for arg in argv):
        print('Run the 1 Gbps addition: alpha=0.1, 2030 CP, four demands, three governance regimes.')
        print('Exactly the existing JSM, SM, TM and LI methods; beta =', repr(protocol['beta']))
        print('Default output:', default_output)
        print('Options:')
        print('  --dry-run                 Write the 12-case plan without data loading or solving')
        print('  --prepare-only            Validate inputs and write commands without solving')
        print('  --out PATH                Separate result directory')
        print('  --workers N / --cpus N    1..20 workers (default 12)')
        print('  --case-ids ID [ID ...]    Select any of the 12 configurations')
        print('  --carbon-dataset-dir PATH Root containing EM-CPNDCNZ')
        print('  --profiles PATH          Complete 185-day compact profiles')
        print('  --workload-cache-dir PATH Existing paired workload cache; alternative to --profiles')
        print('  --workload-path PATH     Original workload trace location')
        print('  --memory-budget-gb N     Default 200')
        print('  --memory-reserve-gib N   Default 48')
        print('  --smoke-hours N          1..168 diagnostic hours in a debug_Nh subdirectory')
        print('Re-run the same command to resume verified completed configurations.')
        return 0

    forbidden = ('--alphas', '--betas', '--include-reference')
    if any(arg.split('=', 1)[0] in forbidden for arg in argv):
        raise ValueError('This launcher fixes alpha=0.1 and the exact 1 Gbps beta; use --case-ids to select cases')
    print(f"1 Gbps addition: alpha=0.1, beta={protocol['beta']:.15g}, service=450 GB/h per GPU; both endpoint quotas scale together.", flush=True)
    defaults = ['--alphas', '0.1', '--betas', repr(protocol['beta']),
                '--workers', '12', '--out', str(default_output)]
    return experiment.main(defaults + list(argv))


if __name__ == '__main__':
    try:
        sys.exit(main(__file__, None, sys.argv[1:]))
    except KeyboardInterrupt:
        print('Interrupted; re-run the same command to resume verified jobs.', file=sys.stderr)
        sys.exit(130)
