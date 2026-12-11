"""Run a native-data-verified warm-start test in the existing WSL GPU environment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import signal

from benchmarks.artifacts import write_json
from run_benchmarks import ROOT, launch_in_wsl
from .data import Spec, code_manifest, definition, prepare_dataset


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='runs/alfworld_warmstart/baseline')
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--train-tasks', type=int, default=48)
    p.add_argument('--dev-tasks', type=int, default=24)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--hours', type=float, default=4., help='Cumulative GPU-phase cap; native CPU data preparation is separate')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Validate/tokenize native training demonstrations on CPU')
    mode.add_argument('--report-only', action='store_true')
    mode.add_argument('--gpu-smoke', action='store_true', help='Two real supervised updates only; not a learning experiment')
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return p


def verify_sources(study):
    from benchmarks.nonstationary.forked.state import file_digest
    if study['code'] != code_manifest():
        raise ValueError('Warm-start code or configuration changed; preserve the existing test and use a fresh --root')
    if any(not Path(name).is_file() or file_digest(name) != sha for name, sha in study['task_files'].items()):
        raise ValueError('Native task files changed after the protocol was frozen')


def worker(args, root, study):
    from .training import train_worker
    log = root/'logs'/('gpu_smoke.log' if args.gpu_smoke else 'warmstart.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', buffering=1) as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        try:
            verify_sources(study)
            train_worker(root, study, smoke=args.gpu_smoke)
        except Exception as error:
            write_json(log.with_suffix('.failure.json'), {'identity': study['identity'],
                'kind': type(error).__name__, 'message': str(error), 'log': str(log)})
            raise
    return 0


def run(args, root):
    from benchmarks.confidence.runner import read_canonical, Budget, require_idle_gpu
    from benchmarks.process import run_process
    from .reporting import report
    spec = Spec(seed=args.seed, train_tasks=args.train_tasks, development_tasks=args.dev_tasks,
                epochs=args.epochs, hours=args.hours)
    study = definition(root, spec)
    path = root/'experiment.json'
    if path.exists() and read_canonical(path) != study:
        raise ValueError('Warm-start design changed; use a fresh --root')
    write_json(path, study)
    data = prepare_dataset(root, study)
    print(f'Native data ready: {data["games"]} training games, {data["examples"]} response examples.', flush=True)
    if args.prepare_only:
        return 0
    if (root/'complete.json').exists() and not args.gpu_smoke:
        result = report(root, study)
        print(f'Already completed: {result["readiness"]}. Results: {root/"results/report.md"}')
        return 0
    work = root/'validation' if args.gpu_smoke else root
    if args.gpu_smoke and (work/'smoke.json').exists():
        saved = json.loads((work/'smoke.json').read_text())
        if saved['identity'] != study['identity'] or not saved['complete']:
            raise ValueError('Saved GPU smoke belongs to another test')
        print(json.dumps(saved, indent=2))
        return 0
    status = {'status': 'waiting_for_gpu', 'identity': study['identity'],
              'purpose': 'optimizer_smoke_only' if args.gpu_smoke else 'baseline_warmstart_diagnostic'}
    write_json(work/'system_run.json', status)
    try:
        require_idle_gpu()
        with Budget(work/'budget.json', study['identity'], .25 if args.gpu_smoke else spec.hours) as budget:
            status['status'] = 'running'
            write_json(work/'system_run.json', status)
            command = [sys.executable, '-u', 'run_alfworld_warmstart.py', '--root', str(root), '--worker']
            if args.gpu_smoke:
                command.append('--gpu-smoke')
            print(f'Running {status["purpose"]}. Log: {root/"logs"/("gpu_smoke.log" if args.gpu_smoke else "warmstart.log")}', flush=True)
            run_process(command, timeout=budget.remaining)
            if args.gpu_smoke:
                result = json.loads((work/'smoke.json').read_text())
                if not result['complete']:
                    raise RuntimeError('GPU optimizer smoke did not finish')
                print(json.dumps(result, indent=2), flush=True)
                status['status'] = 'smoke_complete'
            else:
                result = report(root, study)
                if not result['complete']:
                    raise RuntimeError('Warm-start worker exited without both evaluations')
                status.update(status='complete', readiness=result['readiness'])
                print(f'Completed: {result["readiness"]}. Results: {root/"results/report.md"}', flush=True)
        return 0
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        status['status'] = 'interrupted_or_deadline'
        print('Stopped. Resume with the same command; the cumulative GPU budget is preserved.', flush=True)
        return 124
    except Exception as error:
        status.update(status='failed', error=str(error))
        failure = root/'logs'/('gpu_smoke.failure.json' if args.gpu_smoke else 'warmstart.failure.json')
        if isinstance(error, subprocess.CalledProcessError) and failure.exists():
            detail = json.loads(failure.read_text())
            if detail['identity'] == study['identity']:
                status['error'] = detail['message']
        print(f'Warm-start error: {status["error"]}', file=sys.stderr)
        raise
    finally:
        if (work/'budget.json').exists():
            status['spent_seconds'] = json.loads((work/'budget.json').read_text())['spent_seconds']
        write_json(work/'system_run.json', status)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        from run_adaptation_diagnostic import linux_path
        if not any(v in argv for v in ('--prepare-only', '--report-only')) and not ac_connected():
            raise RuntimeError('Connect AC power before the warm-start GPU test')
        for i, value in enumerate(argv):
            if i and argv[i-1] == '--root' and len(value) > 1 and value[1] == ':':
                argv[i] = linux_path(Path(value).resolve())
            elif value.startswith('--root=') and len(value) > 8 and value[8] == ':':
                argv[i] = '--root='+linux_path(Path(value[7:]).resolve())
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_alfworld_warmstart.py')
    os.chdir(ROOT)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    args = parser().parse_args(argv)
    root = Path(args.root).resolve()
    from benchmarks.confidence.runner import read_canonical, exclusive
    if args.worker:
        return worker(args, root, read_canonical(root/'experiment.json'))
    if args.report_only:
        from .reporting import report
        result = report(root, read_canonical(root/'experiment.json'))
        print(json.dumps(result, indent=2))
        print(f'Results: {root/"results/report.md"}')
        return 0
    with exclusive(root):
        def interrupted(*_):
            raise KeyboardInterrupt()
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            return run(args, root)
        finally:
            signal.signal(signal.SIGTERM, previous)
