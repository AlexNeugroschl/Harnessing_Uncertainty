"""One-command preparation, budget freezing, paired training, resume and reports."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time

from benchmarks.artifacts import write_json
from run_benchmarks import ROOT, launch_in_wsl
from .protocol import ARMS, Protocol, arm_config, code_manifest, digest, select_workload, specs, verify_artifacts
from .preparation import PreparationRejected, rejection_message, report_preparation


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='runs/confidence_curiosity/overnight')
    p.add_argument('--hours', type=float, default=12., help='Cumulative GPU-study cap, including preparation')
    p.add_argument('--extra-hours', type=float, default=0., help='Explicit additional time for resuming an exhausted frozen study')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true', help='Validate and save the CPU-only design, without GPU work')
    mode.add_argument('--prepare-only', action='store_true', help='Run native qualification and freeze the common workload')
    mode.add_argument('--report-only', action='store_true')
    p.add_argument('--no-wait', action='store_true', help='Fail immediately if the queued mechanism check is not ready')
    p.add_argument('--wait-hours', type=float, default=4., help='Maximum prerequisite wait; outside the study clock')
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    p.add_argument('--worker', choices=('prepare', 'branch'), help=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    p.add_argument('--arm', choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument('--target', type=int, help=argparse.SUPPRESS)
    return p


@contextmanager
def exclusive(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root/'runner.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another runner already owns this study directory') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class Budget:
    """Persist cumulative wall time, including interruptions, every five seconds."""
    def __init__(self, path, identity, hours, *, clock=time.monotonic):
        self.path, self.identity, self.limit, self.clock = Path(path), identity, hours*3600, clock
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        if previous is not None and previous['identity'] != identity:
            raise ValueError('Budget belongs to a different study')
        self.base = previous['spent_seconds'] if previous else 0.
        if not math.isfinite(self.base) or self.base < 0:
            raise ValueError('Invalid saved budget')
        self.started = clock()
        self.stop = threading.Event()
        self.thread = None

    @property
    def spent(self):
        return self.base+self.clock()-self.started

    @property
    def remaining(self):
        return max(0., self.limit-self.spent)

    def save(self):
        write_json(self.path, {'identity': self.identity, 'spent_seconds': self.spent,
            'hard_limit_seconds': self.limit, 'heartbeat_unix': time.time(),
            'crash_accounting': 'Up to five seconds since the last heartbeat can be uncharged after abrupt power loss.'})

    def __enter__(self):
        self.save()
        def heartbeat():
            while not self.stop.wait(5):
                self.save()
        self.thread = threading.Thread(target=heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.save()


def definition(root, protocol):
    import dataclasses
    from benchmarks.evaluate import select_tasks
    from empg.config import config_dict
    from empg.envs.base import make_benchmark
    from benchmarks.nonstationary.forked.state import file_digest
    protocol.validate()
    cfg = arm_config(ARMS[0], root, protocol.seeds[0], protocol.min_updates)
    benchmark = make_benchmark(cfg.benchmark, **cfg.env)
    try:
        tasks = {}
        for name, split, count, offset in [('train', 'train', protocol.train_tasks, 0),
                ('development', 'valid_seen', protocol.development_tasks, 1),
                ('calibration', 'valid_seen', protocol.calibration_tasks, 2),
                ('confirmation', 'valid_unseen', protocol.confirmation_tasks, 3)]:
            available = benchmark.tasks(split)
            if name == 'calibration':
                available = [t for t in available if t not in tasks['development']]
            if len(available) < count:
                raise ValueError(f'Not enough native tasks for {name}')
            ec = dataclasses.replace(cfg.eval, max_tasks=count, selection_seed=protocol.selection_seed+offset)
            tasks[name] = select_tasks(available, benchmark, ec)
        if any(set(tasks[a]) & set(tasks[b]) for a, b in
               [('train', 'development'), ('train', 'confirmation'), ('development', 'confirmation'),
                ('development', 'calibration')]):
            raise ValueError('ALFWorld task panels overlap across splits')
    finally:
        benchmark.close()
    files = [path for panel in tasks.values() for task in panel
             for path in (Path(task), Path(task).parent/'traj_data.json')]
    if any(not path.is_file() for path in files):
        raise ValueError('Native ALFWorld task files are missing')
    result = {'schema': 1, 'protocol': protocol.to_dict(), 'arms': list(ARMS), 'tasks': tasks,
        'task_files': {str(path): file_digest(path) for path in files}, 'code': code_manifest(),
        'prototype_configs': {arm: config_dict(arm_config(arm, root, protocol.seeds[0], protocol.min_updates)) for arm in ARMS},
        'primary': 'Paired seed difference in development success AUC: uncertainty-gated minus matched-budget curiosity.',
        'secondary': ['Uncertainty-gated minus EMPG', 'Constant curiosity minus EMPG',
                      'Final valid_unseen success at temperatures 1.0 and 0.4'],
        'scope': 'Exploratory stationary ALFWorld study; no non-stationary efficacy claim.',
        'budget_rule': 'Choose common rounds from native baseline timings only, before any main-arm training. Eight-round minimum; stop preparation if nonzero task-success feedback or evaluation headroom is absent.',
        'method': 'Preserve EMPG g and positive future clarity; add eta=0.02 times first-visit novelty, optionally gated by current-step batch-normalized entropy. Match budgets per trajectory on the same counterfactual data, not across independently learned policies.'}
    result['identity'] = digest(result)
    return result


def read_canonical(path):
    value = json.loads(Path(path).read_text())
    if value.get('identity') != digest({k: v for k, v in value.items() if k != 'identity'}):
        raise ValueError('Saved experiment definition changed')
    return value


def verify_profile(root, definition_id):
    profile = json.loads((root/'preparation/profile.json').read_text())
    if profile['identity'] != definition_id:
        raise ValueError('Native preparation belongs to a different definition')
    verify_artifacts(root/'preparation', profile['artifacts'])
    if not profile['passed'] or not profile['replay_passed']:
        raise PreparationRejected(rejection_message(profile))
    return profile


def mechanism_ready():
    """Reuse the existing paired GPU check as a prerequisite, never as efficacy evidence."""
    root = ROOT/'runs/confidence_curiosity/smoke'
    path = root/'results/summary.json'
    if not path.exists():
        workflow = ROOT/'runs/confidence_curiosity/workflow/system_run.json'
        if workflow.exists() and json.loads(workflow.read_text())['status'] == 'failed':
            raise RuntimeError('The queued mechanism workflow failed; inspect its logs before running the full study')
        return None
    from benchmarks.confidence_smoke import report
    study = read_canonical(root/'experiment.json')
    if study['core_sha256'] != code_manifest()['core_sha256']:
        raise ValueError('The core method changed after the mechanism check; repeat that check in the configured prerequisite root')
    result = report(root, study)
    if not result['complete']:
        return None
    if not result['paired_initialization_and_rollouts'] or not result['mechanism_exercised']:
        raise RuntimeError('Mechanism check did not exercise a paired, active curiosity signal')
    from benchmarks.nonstationary.forked.state import file_digest
    return {'identity': study['identity'], 'summary_sha256': file_digest(path)}


def wait_for_mechanism(args):
    started = time.monotonic()
    while True:
        result = mechanism_ready()
        if result:
            return result
        if args.no_wait or time.monotonic()-started >= args.wait_hours*3600:
            raise RuntimeError('The queued ALFWorld mechanism check is not complete. '
                               'Finish run_research_followup.py first, then run this command again.')
        print('Waiting for the queued diagnostic and ALFWorld mechanism check; study clock has not started.', flush=True)
        time.sleep(30)


def require_idle_gpu(wait_seconds=120., *, clock=time.monotonic, sleep=time.sleep):
    executable = shutil.which('nvidia-smi')
    if executable is None and Path('/usr/lib/wsl/lib/nvidia-smi').is_file():
        executable = '/usr/lib/wsl/lib/nvidia-smi'
    if executable is None:
        raise RuntimeError('Cannot check GPU availability: nvidia-smi was not found')
    started = clock()
    previous = None
    while True:
        result = subprocess.run([executable, '--query-compute-apps=pid,process_name', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True)
        active = [line for line in result.stdout.splitlines() if line.strip() and 'No running' not in line]
        if not active:
            return
        remaining = wait_seconds-(clock()-started)
        if remaining <= 0:
            raise RuntimeError('GPU compute processes are already active after the release grace period. '
                               'Finish those jobs before starting this study: '+'; '.join(active))
        if active != previous:
            print('Waiting for GPU contexts to be released; study clock has not started: '+'; '.join(active), flush=True)
            previous = active
        sleep(min(2., remaining))


def worker_command(args, root, kind, **options):
    command = [sys.executable, '-u', 'run_confidence_study.py', '--root', str(root),
               '--hours', str(args.hours), '--worker', kind]
    for name, value in options.items():
        command.extend(['--'+name.replace('_', '-'), str(value)])
    return command


def worker(args, root):
    from .engine import prepare, run_branch
    study = read_canonical(root/('definition.json' if args.worker == 'prepare' else 'experiment.json'))
    # Worker invocations cannot bypass frozen code/data identity checks.
    if study['code'] != code_manifest():
        raise ValueError('Numerical code changed after the study was frozen')
    from benchmarks.nonstationary.forked.state import file_digest
    if any(not Path(name).is_file() or file_digest(name) != sha for name, sha in study['task_files'].items()):
        raise ValueError('ALFWorld task data changed')
    log = root/'logs'/('preparation.log' if args.worker == 'prepare' else f'{args.arm}_s{args.seed}.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', buffering=1) as handle:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        try:
            if args.worker == 'prepare':
                prepare(root, study)
            else:
                p = Protocol.from_dict(study['protocol'])
                if args.seed not in p.seeds or args.arm not in ARMS:
                    raise ValueError('Worker is outside the predeclared cohort')
                run_branch(root, study, args.seed, args.arm, args.target)
        except Exception as error:
            write_json(log.with_suffix('.failure.json'), {'identity': study['identity'],
                'kind': type(error).__name__, 'message': str(error), 'log': str(log)})
            raise
    return 0


def run(args, root):
    from benchmarks.process import run_process
    from benchmarks.nonstationary.forked.state import file_digest
    from .reporting import report
    definition_path, plan_path = root/'definition.json', root/'experiment.json'
    if definition_path.exists() and (root/'preparation/profile.json').exists() and not plan_path.exists():
        saved = read_canonical(definition_path)
        diagnostic = report_preparation(root, saved)
        if not diagnostic['qualification']['passed']:
            message = rejection_message(json.loads((root/'preparation/profile.json').read_text()))
            write_json(root/'system_run.json', {'status': 'qualification_failed',
                'definition_identity': saved['identity'], 'error': message,
                'spent_seconds': diagnostic['spent_seconds']})
            raise PreparationRejected(message)
    protocol = Protocol(hours=args.hours)
    draft = definition(root, protocol)
    if definition_path.exists():
        if read_canonical(definition_path) != draft:
            raise ValueError('Code, data or protocol changed; preserve this experiment and use a fresh --root')
    else:
        write_json(definition_path, draft)
    if args.plan_only:
        print(json.dumps({'status': 'design_only', 'definition': draft,
            'note': 'No native timing measurement or learning budget is frozen yet.'}, indent=2))
        return 0
    status = {'status': 'waiting_for_prerequisites', 'definition_identity': draft['identity']}
    def interrupted(*_):
        raise KeyboardInterrupt()
    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        write_json(root/'system_run.json', status)
        prerequisite = wait_for_mechanism(args)
        status['status'] = 'waiting_for_gpu'
        write_json(root/'system_run.json', status)
        require_idle_gpu()
        if shutil.disk_usage(root).free < 15*2**30:
            raise RuntimeError('Reserve at least 15 GiB of free space for full-state checkpoints and adapters')
        with Budget(root/'budget.json', draft['identity'], args.hours+args.extra_hours) as budget:
            status['status'] = 'preparing'
            write_json(root/'system_run.json', status)
            if plan_path.exists():
                study = read_canonical(plan_path)
                if study['definition_identity'] != draft['identity']:
                    raise ValueError('Frozen workload belongs to another definition')
                if file_digest(root/'preparation/profile.json') != study['profile_sha256']:
                    raise ValueError('Frozen native timing evidence changed')
                verify_profile(root, draft['identity'])
            else:
                profile_path = root/'preparation/profile.json'
                if not profile_path.exists():
                    print('Running independent baseline pilot, full-state replay and maximum-context memory check. '
                          f'Log: {root / "logs/preparation.log"}', flush=True)
                    run_process(worker_command(args, root, 'prepare'), timeout=budget.remaining)
                profile = verify_profile(root, draft['identity'])
                if draft['code'] != code_manifest():
                    raise ValueError('Code or configuration changed during preparation; preserve the evidence and use a fresh root')
                workload = select_workload(protocol, profile, budget.spent)
                study = {**{k: v for k, v in draft.items() if k != 'identity'},
                    'definition_identity': draft['identity'], 'mechanism_prerequisite': prerequisite,
                    'workload': workload, 'runtime': profile['runtime'],
                    'profile_sha256': file_digest(profile_path)}
                study['identity'] = digest(study)
                write_json(plan_path, study)
            status.update(identity=study['identity'], workload=study['workload'])
            print(json.dumps(study['workload'], indent=2), flush=True)
            if args.prepare_only:
                status['status'] = 'prepared'
                return 0
            for spec in specs(protocol, study['workload']['updates']):
                directory = root/'branches'/f"{spec['arm']}_s{spec['seed']}"
                if (directory/'complete.json').exists():
                    from .engine import verify_branch
                    verify_branch(directory, study, spec['seed'], spec['arm'])
                    continue
                status.update(status='running', current=spec, remaining_seconds=budget.remaining)
                write_json(root/'system_run.json', status)
                print(f"Running {spec}; log: {root/'logs'/(spec['arm']+'_s'+str(spec['seed'])+'.log')}", flush=True)
                run_process(worker_command(args, root, 'branch', **spec), timeout=budget.remaining)
                report(root, study, plot=False)
            final = report(root, study)
            if not final['complete']:
                raise RuntimeError('The fixed experiment did not complete every branch')
            status['status'] = 'complete'
            print(f'Complete. Results: {root / "results/report.md"}', flush=True)
            return 0
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        status['status'] = 'interrupted_or_deadline'
        print('Stopped at the cumulative deadline or interruption. Committed full states are resumable.', flush=True)
        return 124
    except BaseException as error:
        message = str(error)
        failure = root/'logs/preparation.failure.json'
        rejected = isinstance(error, PreparationRejected)
        if isinstance(error, subprocess.CalledProcessError) and status['status'] == 'preparing':
            if failure.exists():
                detail = json.loads(failure.read_text())
                if detail['identity'] == draft['identity']:
                    message = detail['message']
                    rejected = detail['kind'] == 'PreparationRejected'
            print(f'Preparation worker failed: {message}\nLog: {root/"logs/preparation.log"}', file=sys.stderr)
        status.update(status='qualification_failed' if rejected else 'failed', error=message)
        if (root/'preparation/profile.json').exists() and not plan_path.exists():
            report_preparation(root, draft)
        if rejected:
            raise PreparationRejected(message) from error
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        if (root/'budget.json').exists():
            status['spent_seconds'] = json.loads((root/'budget.json').read_text())['spent_seconds']
        write_json(root/'system_run.json', status)
        if plan_path.exists():
            report(root, read_canonical(plan_path), plot=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        if '--plan-only' not in argv and '--report-only' not in argv and not ac_connected():
            raise RuntimeError('Connect AC power before starting the overnight GPU study')
        from run_adaptation_diagnostic import linux_path
        for i, value in enumerate(argv):
            if i and argv[i-1] == '--root' and len(value) > 1 and value[1] == ':':
                argv[i] = linux_path(Path(value).resolve())
            elif value.startswith('--root=') and len(value) > 8 and value[8] == ':':
                argv[i] = '--root='+linux_path(Path(value[7:]).resolve())
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_confidence_study.py')
    os.chdir(ROOT)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    args = parser().parse_args(argv)
    if (not math.isfinite(args.extra_hours) or args.extra_hours < 0
            or not math.isfinite(args.wait_hours) or args.wait_hours < 0):
        raise ValueError('Invalid extra time or prerequisite wait limit')
    Protocol(hours=args.hours).validate()
    root = Path(args.root).resolve()
    if args.worker:
        return worker(args, root)
    if args.report_only:
        from .reporting import report
        if (root/'experiment.json').exists():
            report(root, read_canonical(root/'experiment.json'))
            print(f'Results: {root / "results/report.md"}')
        else:
            summary = report_preparation(root, read_canonical(root/'definition.json'))
            print(json.dumps(summary, indent=2))
            print(f'Results: {root / "results/preparation_report.md"}')
        return 0
    with exclusive(root):
        try:
            return run(args, root)
        except PreparationRejected as error:
            print(str(error), file=sys.stderr)
            return 3
