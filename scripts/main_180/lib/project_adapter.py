import _bootstrap
import importlib.util
import sys


def load_runner():
    name = 'wan_carbon_timezone_extension_runner'
    if name in sys.modules:
        return sys.modules[name]
    path = _bootstrap.NETWORK_DIR / 'run_scheduling_carbon_reference.py'
    spec = importlib.util.spec_from_file_location(name, path)
    runner = importlib.util.module_from_spec(spec)
    sys.modules[name] = runner
    spec.loader.exec_module(runner)
    return runner
