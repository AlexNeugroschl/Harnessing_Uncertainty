"""Finish the duration diagnostic, then run the paired ALFWorld mechanism check."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.artifacts import write_json
from run_benchmarks import ROOT


def diagnostic_ready(root, expected_identity=None):
    from benchmarks.nonstationary.adaptation_diagnostic import verify_completed
    path = root/'system_run.json'
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    if expected_identity is not None and status['identity'] != expected_identity:
        raise ValueError('Diagnostic definition changed while waiting')
    if status['status'] in ('failed', 'interrupted_or_deadline'):
        raise RuntimeError('The duration diagnostic stopped; the follow-up will not run on incomplete evidence')
    if status['status'] != 'complete':
        return False
    experiment = json.loads((root/'experiment.json').read_text())
    if status['identity'] != experiment['identity']:
        raise ValueError('Diagnostic status belongs to another definition')
    for seed in experiment['protocol']['seeds']:
        verify_completed(root/f's{seed}', experiment)
    return True


def run_logged(command, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', buffering=1) as output:
        subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-root', default='runs/nonstationary/adaptation_diagnostic')
    parser.add_argument('--smoke-root', default='runs/confidence_curiosity/smoke')
    parser.add_argument('--max-wait-hours', type=float, default=7.)
    args = parser.parse_args()
    if not math.isfinite(args.max_wait_hours) or args.max_wait_hours <= 0:
        raise ValueError('The follow-up wait limit must be finite and positive')
    os.chdir(ROOT)
    pilot = Path(args.pilot_root).resolve();smoke = Path(args.smoke_root).resolve()
    workflow = smoke.parent/'workflow'
    started = time.monotonic()
    expected_identity = json.loads((pilot/'experiment.json').read_text())['identity']
    status = {'status': 'waiting_for_diagnostic', 'pilot_root': str(pilot), 'smoke_root': str(smoke),
              'diagnostic_identity': expected_identity}
    write_json(workflow/'system_run.json', status)
    try:
        while not diagnostic_ready(pilot, expected_identity):
            if time.monotonic()-started > args.max_wait_hours*3600:
                raise TimeoutError('Duration diagnostic did not finish before the follow-up wait limit')
            time.sleep(10)
        status['status'] = 'analyzing_diagnostic';write_json(workflow/'system_run.json', status)
        run_logged([sys.executable, '-u', '-m', 'benchmarks.nonstationary.adaptation_analysis',
                    '--root', str(pilot)], workflow/'diagnostic_analysis.log')
        status['status'] = 'running_confidence_mechanism_check';write_json(workflow/'system_run.json', status)
        if os.name == 'nt':
            from run_adaptation_diagnostic import linux_path
            smoke_argument = linux_path(smoke)
        else:
            smoke_argument = str(smoke)
        run_logged([sys.executable, '-u', 'run_confidence_smoke.py', '--root', smoke_argument],
                   workflow/'confidence_smoke.log')
        summary = json.loads((smoke/'results/summary.json').read_text())
        if not summary['complete'] or not summary['paired_initialization_and_rollouts']:
            raise RuntimeError('Confidence mechanism check did not complete all paired arms')
        status['status'] = 'complete'
        status['confidence_readiness'] = summary['readiness']
    except BaseException as error:
        status.update(status='failed', error=str(error));raise
    finally:
        status['seconds'] = time.monotonic()-started
        write_json(workflow/'system_run.json', status)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
