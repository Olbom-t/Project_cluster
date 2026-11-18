"""Run the research analyses in dependency order and record POSIX resource use."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    measurements = []
    for script in ('screen', 'trees', 'relaxed', 'adaptive', 'stability', 'perturbations', 'conclude', 'validate'):
        command = [sys.executable, str(here / f'{script}.py')]
        if script != 'conclude':
            command.extend(['--tables', str(args.tables.resolve())])
        start = time.perf_counter()
        child = subprocess.Popen(command, env=environment)
        peak_kib = None
        if sys.platform.startswith('linux'):
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            peak_kib = usage.ru_maxrss
        else:
            child.wait()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        measurements.append(dict(script=script, seconds=time.perf_counter()-start, peak_kib=peak_kib))
    (here/'runtime.json').write_text(json.dumps(dict(platform=platform.platform(), scripts=measurements), indent=2))


if __name__ == '__main__':
    main()
