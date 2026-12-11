"""Resume a paired, native-calibrated curiosity study from a common saved adapter."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import ARMS, Protocol, digest, specs, verify_artifacts
from benchmarks.confidence.runner import Budget, exclusive, read_canonical, require_idle_gpu
from run_benchmarks import ROOT, launch_in_wsl
from .protocol import source_evidence, definition, code_manifest, config, allocate


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='runs/confidence_curiosity/warmstarted_12h')
    p.add_argument('--source', default='runs/alfworld_warmstart/baseline')
    p.add_argument('--hours', type=float, default=12., help='Cumulative study cap, including native preparation')
    p.add_argument('--extra-hours', type=float, default=0., help='Explicit additional resume time; never adds training rounds')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    p.add_argument('--worker', choices=('prepare', 'branch'), help=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    p.add_argument('--arm', choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument('--target', type=int, help=argparse.SUPPRESS)
    return p


def verify_sources(study):
    from benchmarks.nonstationary.forked.state import file_digest
    from empg.config import adapter_fingerprint
    if study['code'] != code_manifest():
        raise ValueError('Frozen study code changed; preserve the evidence and use a fresh root')
    if any(not Path(name).is_file() or file_digest(name) != sha for name, sha in study['task_files'].items()):
        raise ValueError('Frozen ALFWorld task files changed')
    source = study['source']
    verify_artifacts(source['root'], source['files'])
    if adapter_fingerprint(source['adapter']) != source['adapter_sha256']:
        raise ValueError('The common warm-start adapter changed')


def verify_profile(root, identity):
    profile = json.loads((root/'preparation/profile.json').read_text())
    if (profile['identity'] != identity or not profile['passed'] or not profile['fresh_optimizer']
            or not profile['exact_replay_passed']):
        raise ValueError('Native preparation does not belong to this common initialization')
    verify_artifacts(root/'preparation', profile['artifacts'])
    return profile


def worker(args, root):
    study = read_canonical(root/('definition.json' if args.worker == 'prepare' else 'experiment.json'))
    log = root/'logs'/('preparation.log' if args.worker == 'prepare' else f'{args.arm}_s{args.seed}.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', buffering=1) as output:
        os.dup2(output.fileno(), 1);os.dup2(output.fileno(), 2)
        try:
            verify_sources(study)
            if args.worker == 'prepare':
                from .calibration import calibrate
                calibrate(root, study)
            else:
                from benchmarks.confidence.engine import run_branch
                p = Protocol.from_dict(study['protocol'])
                if args.seed not in p.seeds or args.arm not in ARMS:
                    raise ValueError('Worker is outside the fixed method/seed cohort')
                cfg = config(root, study['source'], args.arm, args.seed, study['workload']['updates'], study['hardware'])
                run_branch(root, study, args.seed, args.arm, args.target, cfg=cfg)
        except Exception as error:
            write_json(log.with_suffix('.failure.json'), {'study_identity': study['identity'],
                'kind': type(error).__name__, 'message': str(error), 'log': str(log)})
            raise
    return 0


def command(args, root, kind, **options):
    result = [sys.executable, '-u', 'run_warmstarted_curiosity.py', '--root', str(root),
              '--hours', str(args.hours), '--worker', kind]
    for name, value in options.items():
        result.extend(['--'+name, str(value)])
    return result


def run_worker(args, root, kind, timeout, **options):
    from benchmarks.process import run_process
    log = root/'logs'/('preparation.log' if kind == 'prepare' else f'{options["arm"]}_s{options["seed"]}.log')
    started = time.time()
    print(f'Running {kind}: {options}; log: {log}', flush=True)
    try:
        run_process(command(args, root, kind, **options), timeout=timeout)
    except subprocess.CalledProcessError as error:
        failure = log.with_suffix('.failure.json')
        if failure.exists() and failure.stat().st_mtime >= started:
            detail = json.loads(failure.read_text())
            raise RuntimeError(f'{detail["kind"]}: {detail["message"]}. Log: {log}') from error
        raise RuntimeError(f'Worker exited with status {error.returncode}. Log: {log}') from error


def run(args, root):
    from benchmarks.nonstationary.forked.state import file_digest
    from benchmarks.confidence.reporting import report
    protocol = Protocol(hours=args.hours, selection_seed=20261210, timing_margin=1.25)
    source = source_evidence(Path(args.source))
    draft = definition(root, source, protocol)
    path = root/'definition.json'
    if path.exists() and read_canonical(path) != draft:
        raise ValueError('Code, source adapter or fixed protocol changed; use a fresh root')
    write_json(path, draft)
    if args.plan_only:
        print(json.dumps({'status': 'design_only', 'identity': draft['identity'],
            'source_success': source['development_success'], 'arms': list(ARMS),
            'seeds': list(protocol.seeds), 'panels': {k: len(v) for k, v in draft['tasks'].items()},
            'note': 'Native hardware selection and common training budget are not yet measured.'}, indent=2))
        return 0
    status = {'status': 'waiting_for_gpu', 'definition_identity': draft['identity']}
    plan_path = root/'experiment.json'
    try:
        write_json(root/'system_run.json', status)
        if plan_path.exists():
            saved = read_canonical(plan_path)
            if (root/'results/summary.json').exists() and json.loads((root/'results/summary.json').read_text())['complete']:
                report(root, saved)
                print(f'Already complete. Results: {root/"results/report.md"}')
                status['status'] = 'complete'
                return 0
        require_idle_gpu()
        if shutil.disk_usage(root).free < 15*2**30:
            raise RuntimeError('Reserve at least 15 GiB for full optimizer/RNG checkpoints and adapters')
        with Budget(root/'budget.json', draft['identity'], args.hours+args.extra_hours) as budget:
            if plan_path.exists():
                study = read_canonical(plan_path)
                if study['definition_identity'] != draft['identity']:
                    raise ValueError('Frozen workload belongs to another definition')
                if file_digest(root/'preparation/profile.json') != study['profile_sha256']:
                    raise ValueError('Native preparation evidence changed')
                verify_profile(root, draft['identity'])
            else:
                status['status'] = 'preparing';write_json(root/'system_run.json', status)
                if not (root/'preparation/profile.json').exists():
                    run_worker(args, root, 'prepare', budget.remaining)
                profile = verify_profile(root, draft['identity'])
                if draft['code'] != code_manifest():
                    raise ValueError('Source changed during native preparation')
                workload = allocate(protocol, profile, budget.spent)
                study = {**{k: v for k, v in draft.items() if k != 'identity'},
                    'definition_identity': draft['identity'], 'hardware': profile['hardware'],
                    'runtime': profile['runtime'], 'initial_weights_sha256': source['weights_sha256'],
                    'profile_sha256': file_digest(root/'preparation/profile.json'), 'workload': workload}
                study['identity'] = digest(study)
                write_json(plan_path, study)
            status.update(identity=study['identity'], hardware=study['hardware'], workload=study['workload'])
            print(json.dumps({'hardware': study['hardware'], **study['workload']}, indent=2), flush=True)
            if args.prepare_only:
                status['status'] = 'prepared'
                return 0
            for job in specs(protocol, study['workload']['updates']):
                from benchmarks.confidence.engine import verify_branch
                directory = root/'branches'/f'{job["arm"]}_s{job["seed"]}'
                if (directory/'complete.json').exists():
                    verify_branch(directory, study, job['seed'], job['arm'])
                    continue
                status.update(status='running', current=job, remaining_seconds=budget.remaining)
                write_json(root/'system_run.json', status)
                run_worker(args, root, 'branch', budget.remaining, **job)
                report(root, study, plot=False)
            result = report(root, study)
            if not result['complete']:
                raise RuntimeError('Not every fixed branch completed')
            status['status'] = 'complete'
            print(f'Completed. Results: {root/"results/report.md"}', flush=True)
            return 0
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        status['status'] = 'interrupted_or_deadline'
        print('Stopped; committed optimizer/RNG checkpoints and cumulative budget were saved.', flush=True)
        return 124
    except Exception as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        if (root/'budget.json').exists():
            status['spent_seconds'] = json.loads((root/'budget.json').read_text())['spent_seconds']
        write_json(root/'system_run.json', status)
        if plan_path.exists():
            report(root, read_canonical(plan_path), plot=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        from run_adaptation_diagnostic import linux_path
        if not any(v in argv for v in ('--plan-only', '--report-only')) and not ac_connected():
            raise RuntimeError('Connect AC power before the warm-started GPU comparison')
        for i, value in enumerate(argv):
            if i and argv[i-1] in ('--root', '--source') and len(value) > 1 and value[1] == ':':
                argv[i] = linux_path(Path(value).resolve())
            elif value.startswith(('--root=', '--source=')):
                name, argument = value.split('=', 1)
                if len(argument) > 1 and argument[1] == ':':
                    argv[i] = name+'='+linux_path(Path(argument).resolve())
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_warmstarted_curiosity.py')
    os.chdir(ROOT)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    # Serving is latency-sensitive; the environment already has four subprocesses.
    # vLLM recommends a single Torch CPU thread to avoid spin-wait contention.
    os.environ.setdefault('OMP_NUM_THREADS', '1');os.environ.setdefault('MKL_NUM_THREADS', '1')
    args = parser().parse_args(argv)
    Protocol(hours=args.hours).validate()
    if not math.isfinite(args.extra_hours) or args.extra_hours < 0:
        raise ValueError('Invalid extra resume time')
    root = Path(args.root).resolve()
    if args.worker:
        return worker(args, root)
    if args.report_only:
        from benchmarks.confidence.reporting import report
        report(root, read_canonical(root/'experiment.json'))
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
