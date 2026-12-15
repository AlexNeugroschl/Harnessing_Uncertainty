"""Unbounded runtime control for the frozen allocation experiment.

This module deliberately lives outside allocation_study's frozen source tree.
It reuses its scientific workers and transactions, adding only a stop check at
their existing work-unit boundaries. No optimizer, task, sampling or analysis
parameters change. Runtime-controller hashes are recorded separately.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import re

from benchmarks.artifacts import write_json
from benchmarks.confidence.runner import Budget, exclusive, read_canonical, require_idle_gpu
from benchmarks.allocation_study import runner as frozen
from run_benchmarks import ROOT, launch_in_wsl


class GracefulStop(Exception):
    """The current transaction is saved; no new work should start."""


def require_work_space(root, minimum_bytes=4*2**30):
    """Leave room for the next checkpoint and its preceding committed state."""
    free = shutil.disk_usage(root).free
    if free < minimum_bytes:
        raise GracefulStop(f'Only {free/2**30:.2f} GiB free; free at least '
                           f'{minimum_bytes/2**30:.0f} GiB before resuming')


@contextmanager
def report_lock(root):
    """Serialize report writers without holding the GPU worker lock."""
    import fcntl
    with (Path(root)/'continuous_report.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def publish_report(root, study, **options):
    from benchmarks.allocation_study.reporting import report
    with report_lock(root):
        return report(root, study, **options)


class ContinuousBudget(Budget):
    """Retain existing cumulative accounting without an elapsed-time limit."""
    def __init__(self, path, identity, *, clock=time.monotonic):
        super().__init__(path, identity, 0., clock=clock)
        self.limit = None

    @property
    def remaining(self):
        return float('inf')

    def save(self):
        write_json(self.path, {'identity': self.identity, 'spent_seconds': self.spent,
            'hard_limit_seconds': None, 'mode': 'continuous', 'heartbeat_unix': time.time(),
            'crash_accounting': 'Up to five seconds since the last heartbeat can be uncharged after abrupt power loss.'})


def process_start(pid):
    """Linux start ticks guard against a reused coordinator PID."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except (OSError, ValueError, IndexError):
        return None


def owner_alive(owner):
    return owner.get('start_ticks') is not None and process_start(owner['pid']) == owner['start_ticks']


class StopControl:
    def __init__(self, root, run_id, owner):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', run_id):
            raise ValueError('Invalid continuous invocation identity')
        self.root = Path(root)
        self.path = self.root/'stop_requests'/f'{run_id}.json'
        self.run_id, self.owner = run_id, owner
        self.local = False

    def request(self, *_):
        if not self.local:
            self.local = True
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Parent, worker and --stop CLI may request concurrently. Distinct
            # temporary files avoid racing the shared artifact writer's name.
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.path.parent,
                    prefix=self.path.name+'.', suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({'run_id': self.run_id, 'requested_unix': time.time()}, handle)
            temporary.replace(self.path)

    @property
    def requested(self):
        if self.local:
            return True
        try:
            return json.loads(self.path.read_text()).get('run_id') == self.run_id
        except FileNotFoundError:
            return False

    def check(self):
        if self.requested or not owner_alive(self.owner):
            raise GracefulStop('Stop requested or coordinator exited')


@contextmanager
def stop_signals(control):
    previous = {sig: signal.signal(sig, control.request) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def worker_lock(root):
    """A surviving worker cannot overlap a restarted coordinator's GPU work."""
    import fcntl
    with (Path(root)/'continuous_worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def wait_for_worker(root, control):
    import fcntl
    with (Path(root)/'continuous_worker.lock').open('a') as handle:
        announced = False
        while True:
            control.check()
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle, fcntl.LOCK_UN)
                return
            except BlockingIOError:
                if not announced:
                    print('Waiting for the previous worker to save its current unit and exit.', flush=True)
                    announced = True
                time.sleep(1.)


@contextmanager
def checkpoint_stop_guard(control):
    """Wrap only the frozen workers' existing runtime boundary checks.

    Numerical source is unchanged. With no stop request this calls the same
    original function. On stop, the frozen worker publishes its normal clean
    stop code after the preceding transaction has committed.
    """
    from benchmarks.allocation_study import storage, engine, calibration
    modules = (storage, engine, calibration)
    previous = [m.require_time for m in modules]
    original = storage.require_time
    def guarded(deadline, reserve=180.):
        try:
            control.check()
            require_work_space(control.root)
        except GracefulStop as error:
            raise storage.SessionFinished(str(error)) from error
        return original(deadline, reserve)
    for module in modules:
        module.require_time = guarded
    try:
        yield
    finally:
        for module, function in zip(modules, previous):
            module.require_time = function


def run_worker(root, kind, control, *, arm=None, seed=None, target=None, confirmation=False):
    control.check()
    require_work_space(root)
    log = frozen.worker_log(root, kind, arm, seed, confirmation)
    command = [sys.executable, '-u', 'run_continuous_study.py', '--root', str(root),
        '--worker', kind, '--run-id', control.run_id, '--owner-pid', str(control.owner['pid']),
        '--owner-start', control.owner['start_ticks']]
    for key, value in (('arm', arm), ('seed', seed), ('target', target)):
        if value is not None:
            command.extend(['--'+key, str(value)])
    if confirmation:
        command.append('--confirmation')
    print(f'Running {kind} {arm or ""} {seed if seed is not None else ""}; log: {log}', flush=True)
    started = time.time()
    process = subprocess.Popen(command, start_new_session=True)
    # Signal handlers request a stop; they do not interrupt/kill this wait.
    # The worker observes the request at the next transaction boundary.
    while True:
        try:
            code = process.wait(timeout=1.)
            break
        except subprocess.TimeoutExpired:
            pass
    if code == 75:
        require_work_space(root)
        raise GracefulStop('Worker saved its latest complete unit')
    if code:
        failure = log.with_suffix('.failure.json')
        if failure.exists() and failure.stat().st_mtime >= started:
            detail = json.loads(failure.read_text())
            raise RuntimeError(f'{detail["kind"]}: {detail["message"]}. Log: {log}')
        raise RuntimeError(f'Worker exited with status {code}. Log: {log}')
    control.check()


def controller_manifest():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(), ROOT/'run_continuous_study.py')}


def run(args, root):
    from benchmarks.allocation_study.protocol import jobs, verify_sources
    from benchmarks.confidence.protocol import digest, verify_artifacts
    from benchmarks.nonstationary.forked.state import file_digest
    draft = frozen.definition_for(args, root)
    if args.plan_only:
        print(json.dumps({'mode': 'continuous', 'time_limit_hours': None,
                          'identity': draft['identity'], 'design': draft['design'], 'arms': draft['arms']}, indent=2))
        return 0
    if (root/'complete.json').exists():
        study = read_canonical(root/'experiment.json')
        marker = json.loads((root/'complete.json').read_text())
        if marker['identity'] != study['identity']:
            raise ValueError('Completion belongs to another study')
        verify_artifacts(root, marker['artifacts'])
        publish_report(root, study, verify=True)
        print(f'Already complete. Results: {root/"results/report.md"}', flush=True)
        return 0
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    owner = {'pid': os.getpid(), 'start_ticks': process_start(os.getpid()), 'run_id': run_id,
             'definition_identity': draft['identity']}
    write_json(root/'continuous_owner.json', owner)
    control = StopControl(root, run_id, owner)
    status = {'mode': 'continuous', 'status': 'preflight', 'definition_identity': draft['identity'],
              'run_id': run_id, 'time_limit_hours': None, 'controller_files': controller_manifest()}
    try:
        with stop_signals(control), ContinuousBudget(root/'budget.json', draft['identity']) as budget:
            write_json(root/'system_run.json', status)
            wait_for_worker(root, control)
            verify_sources(draft)
            control.check()
            if draft['design']['stage'] == 'long':
                frozen.pilot_evidence(args, root, draft)
            control.check()
            require_idle_gpu()
            if shutil.disk_usage(root).free < 30*2**30:
                raise RuntimeError('Reserve at least 30 GiB free for study artifacts')
            print(f'Continuous mode: {budget.spent/3600:.2f} active hours recorded. No session or total-time cap. '
                  'Ctrl+C or --stop requests a stop after the current saved unit.', flush=True)
            for kind, evidence in (('prepare', 'profile.json'), ('replay', 'replay.json')):
                control.check()
                if not (root/'preparation'/evidence).exists():
                    status['status'] = 'preparing' if kind == 'prepare' else 'replay_check'
                    write_json(root/'system_run.json', status)
                    run_worker(root, kind, control)
            profile = frozen.qualification(root, draft)
            if (root/'experiment.json').exists():
                study = read_canonical(root/'experiment.json')
                if (study['definition_identity'] != draft['identity']
                        or study['profile_sha256'] != file_digest(root/'preparation/profile.json')
                        or study['replay_sha256'] != file_digest(root/'preparation/replay.json')):
                    raise ValueError('Frozen qualification evidence changed')
            else:
                from benchmarks.allocation_study.calibration import forecast
                verify_sources(draft)
                study = {**{k: v for k, v in draft.items() if k != 'identity'},
                    'definition_identity': draft['identity'], 'runtime': profile['runtime'],
                    'profile_sha256': file_digest(root/'preparation/profile.json'),
                    'replay_sha256': file_digest(root/'preparation/replay.json'), 'forecast': forecast(draft, profile)}
                study['identity'] = digest(study)
                write_json(root/'experiment.json', study)
            print(json.dumps(study['forecast'], indent=2), flush=True)
            control.check()
            if args.prepare_only:
                status['status'] = 'prepared'
                return 0
            if not frozen.baseline_done(root, study):
                status['status'] = 'frozen_baseline'
                write_json(root/'system_run.json', status)
                run_worker(root, 'frozen', control)
            for job in jobs(study):
                control.check()
                if frozen.training_job_done(root, study, job):
                    continue
                status.update(status='training', current=job)
                write_json(root/'system_run.json', status)
                run_worker(root, 'train', control, **job)
                publish_report(root, study, verify=False, plot=False)
            if draft['design']['stage'] == 'long':
                if not frozen.baseline_done(root, study, confirmation=True):
                    status['status'] = 'frozen_confirmation'
                    write_json(root/'system_run.json', status)
                    run_worker(root, 'frozen', control, confirmation=True)
                for seed in study['design']['seeds']:
                    for arm in study['arms']:
                        control.check()
                        if (root/'branches'/f'{arm}_s{seed}'/'complete.json').exists():
                            continue
                        status.update(status='confirmation', current={'seed': seed, 'arm': arm})
                        write_json(root/'system_run.json', status)
                        run_worker(root, 'confirm', control, seed=seed, arm=arm)
                        publish_report(root, study, verify=False, plot=False)
            # finish() writes the final report as well as the completion marker.
            with report_lock(root):
                frozen.finish(root, study)
            status['status'] = 'complete'
            print(f'Completed the fixed scientific workload. Results: {root/"results/report.md"}', flush=True)
            return 0
    except GracefulStop as stopped:
        status.update(status='stopped', reason=str(stopped))
        print('Stopped after saving the current unit. Run the same command to resume.', flush=True)
        return 0
    except Exception as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        if (root/'budget.json').exists():
            status['spent_seconds'] = json.loads((root/'budget.json').read_text())['spent_seconds']
        status['invocation_seconds'] = time.monotonic()-started
        if (root/'experiment.json').exists() and status['status'] != 'complete':
            try:
                publish_report(root, read_canonical(root/'experiment.json'), verify=False, plot=False)
            except Exception as error:
                # A secondary report failure must not hide the training error
                # or turn a saved, intentional stop into a misleading traceback.
                status['report_error'] = f'{type(error).__name__}: {error}'
                print(f'Could not refresh the report: {status["report_error"]}', file=sys.stderr, flush=True)
        write_json(root/'system_run.json', status)
        write_json(root/'continuous_sessions'/f'{run_id}.json', status)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=('overnight', 'long'), default='long')
    for name in ('root', 'source', 'pilot-root', 'history'):
        p.add_argument('--'+name)
    p.add_argument('--rounds', type=int)
    p.add_argument('--allow-inconclusive-pilot', action='store_true')
    modes = p.add_mutually_exclusive_group()
    for name in ('plan-only', 'prepare-only', 'report-only', 'status', 'stop'):
        modes.add_argument('--'+name, action='store_true')
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    p.add_argument('--worker', choices=('prepare', 'replay', 'frozen', 'train', 'confirm'), help=argparse.SUPPRESS)
    for name, kind in (('arm', str), ('seed', int), ('target', int), ('run-id', str),
                       ('owner-pid', int), ('owner-start', str)):
        p.add_argument('--'+name, type=kind, help=argparse.SUPPRESS)
    p.add_argument('--confirmation', action='store_true', help=argparse.SUPPRESS)
    p.set_defaults(deadline=None)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        from run_adaptation_diagnostic import linux_path
        readonly = any(v in argv for v in ('--plan-only', '--report-only', '--status', '--stop', '--help', '-h'))
        if not readonly and not ac_connected():
            raise RuntimeError('Connect AC power before running the GPU study')
        paths = ('--root', '--source', '--pilot-root', '--history')
        for i, value in enumerate(argv):
            if i and argv[i-1] in paths and len(value) > 1 and value[1] == ':':
                argv[i] = linux_path(Path(value).resolve())
            elif any(value.startswith(p+'=') for p in paths):
                name, argument = value.split('=', 1)
                if len(argument) > 1 and argument[1] == ':':
                    argv[i] = name+'='+linux_path(Path(argument).resolve())
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_continuous_study.py')
    os.chdir(ROOT)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ.setdefault('PYTHONHASHSEED', '0')
    args = parser().parse_args(argv)
    root = Path(args.root or f'runs/novelty_allocation_v2/{args.study}').resolve()
    if args.worker:
        owner = {'pid': args.owner_pid, 'start_ticks': args.owner_start}
        if not all((args.run_id, args.owner_pid, args.owner_start)):
            raise ValueError('Continuous worker requires its coordinator identity')
        control = StopControl(root, args.run_id, owner)
        with worker_lock(root), stop_signals(control), checkpoint_stop_guard(control):
            try:
                # A queued child may acquire the lock after its owner exited
                # or after --stop. Do not initialize CUDA in either case.
                control.check()
                require_work_space(root)
            except GracefulStop as stopped:
                print(f'Worker stopped before model initialization: {stopped}', flush=True)
                return 75
            return frozen.worker(args, root)
    if args.stop:
        path = root/'continuous_owner.json'
        owner = json.loads(path.read_text()) if path.exists() else {}
        if not owner_alive(owner):
            print('No active continuous coordinator for this study.')
            return 0
        StopControl(root, owner['run_id'], owner).request()
        print('Stop requested. The worker will finish and save its current unit.', flush=True)
        return 0
    if args.status:
        print(json.dumps({p.stem: json.loads(p.read_text()) for p in
            (root/'system_run.json', root/'budget.json', root/'continuous_owner.json') if p.exists()}, indent=2))
        return 0
    if args.report_only:
        if not (root/'experiment.json').exists():
            print('Native preparation is not complete; no main-method results exist yet.')
            return 0
        publish_report(root, read_canonical(root/'experiment.json'), verify=True)
        return 0
    with exclusive(root):
        return run(args, root)
