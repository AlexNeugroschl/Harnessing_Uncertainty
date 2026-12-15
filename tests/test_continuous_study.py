import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from benchmarks import continuous_study as continuous
from benchmarks.artifacts import write_json


def control(root, run_id='run'):
    return continuous.StopControl(root, run_id,
        {'pid': os.getpid(), 'start_ticks': continuous.process_start(os.getpid())})


def test_accounting_preserves_old_work_without_a_time_limit(tmp_path):
    write_json(tmp_path/'budget.json', {'identity': 'study', 'spent_seconds': 192*3600,
                                     'hard_limit_seconds': 192*3600})
    now = [100.]
    budget = continuous.ContinuousBudget(tmp_path/'budget.json', 'study', clock=lambda: now[0])
    now[0] += 900.
    budget.save()
    saved = json.loads((tmp_path/'budget.json').read_text())
    assert saved['spent_seconds'] == 192*3600+900.
    assert saved['hard_limit_seconds'] is None
    assert budget.remaining == float('inf')
    assert 'Infinity' not in (tmp_path/'budget.json').read_text()
    with pytest.raises(ValueError, match='different study'):
        continuous.ContinuousBudget(tmp_path/'budget.json', 'other')


@pytest.mark.skipif(os.name == 'nt', reason='Continuous workers use Linux process identities')
def test_old_stop_requests_do_not_stop_a_resumed_invocation(tmp_path, monkeypatch):
    first = control(tmp_path, 'first')
    first.request()
    with pytest.raises(continuous.GracefulStop):
        first.check()
    resumed = control(tmp_path, 'second')
    resumed.check()
    monkeypatch.setattr(continuous, 'process_start', lambda pid: 'reused-pid')
    with pytest.raises(continuous.GracefulStop):
        resumed.check()


def test_simultaneous_stop_requests_use_distinct_temporary_files(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    requests = [continuous.StopControl(tmp_path, 'same-run', {}) for _ in range(16)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda request: request.request(), requests))
    saved = json.loads(requests[0].path.read_text())
    assert saved['run_id'] == 'same-run'
    assert not list(requests[0].path.parent.glob('*.tmp'))


@pytest.mark.skipif(os.name == 'nt', reason='Native checkpoint state is restored in WSL')
@pytest.mark.parametrize('stop_mode', ['request', 'low_disk'])
def test_graceful_stop_commits_current_round_and_resumes_identically(tmp_path, monkeypatch, stop_mode):
    from types import SimpleNamespace
    from test_allocation_study_resume import make_study, TinyEngine
    from benchmarks.allocation_study import engine, storage
    from benchmarks.nonstationary.forked.state import load_state, object_digest
    from benchmarks.confidence.protocol import digest
    study = make_study(monkeypatch)
    expected, interrupted = tmp_path/'expected', tmp_path/'interrupted'
    engine.train_branch(expected, study, 'action', 50, 16)
    interrupted.mkdir()
    stopped = control(interrupted, 'first')
    free_bytes = [100*2**30]
    monkeypatch.setattr(continuous.shutil, 'disk_usage', lambda root: SimpleNamespace(free=free_bytes[0]))
    original_round = TinyEngine.round
    def stop_after_round(self, arm, iteration):
        result = original_round(self, arm, iteration)
        if iteration == 3:
            if stop_mode == 'request':
                stopped.request()
            else:
                free_bytes[0] = 3*2**30
        return result
    monkeypatch.setattr(TinyEngine, 'round', stop_after_round)
    original_boundary = engine.require_time
    with continuous.checkpoint_stop_guard(stopped):
        with pytest.raises(storage.SessionFinished):
            engine.train_branch(interrupted, study, 'action', 50, 16)
    assert engine.require_time is original_boundary
    assert (interrupted/'branches/action_s50/snapshots/u0003/state.json').exists()
    assert not (interrupted/'branches/action_s50/snapshots/u0004/state.json').exists()
    monkeypatch.setattr(TinyEngine, 'round', original_round)
    free_bytes[0] = 100*2**30
    with continuous.checkpoint_stop_guard(control(interrupted, 'resumed')):
        engine.train_branch(interrupted, study, 'action', 50, 16)
    identity = digest({'study': study['identity'], 'seed': 50, 'arm': 'action'})
    states = [load_state(p/'branches/action_s50/snapshots/u0016/state.pt', identity)[0]
              for p in (expected, interrupted)]
    assert object_digest(states[0]) == object_digest(states[1])
    engine.verify_complete(interrupted/'branches/action_s50', study)


@pytest.mark.skipif(os.name == 'nt', reason='Linux locks protect surviving GPU workers')
def test_restart_waits_for_surviving_worker_and_can_be_stopped(tmp_path, monkeypatch):
    requested = control(tmp_path)
    monkeypatch.setattr(continuous.time, 'sleep', lambda seconds: requested.request())
    with continuous.worker_lock(tmp_path):
        with pytest.raises(continuous.GracefulStop):
            continuous.wait_for_worker(tmp_path, requested)
    continuous.wait_for_worker(tmp_path, control(tmp_path, 'new-run'))


@pytest.mark.skipif(os.name == 'nt', reason='Native checkpoint state is restored in WSL')
def test_graceful_evaluation_stop_reuses_the_committed_chunk(tmp_path, monkeypatch):
    from test_allocation_study_resume import make_study, TinyEngine, fake_observe
    from benchmarks.allocation_study import storage
    from benchmarks.allocation_study.protocol import config, preset
    from benchmarks.confidence import engine as base
    study = make_study(monkeypatch)
    engine = TinyEngine(config('.', study['source'], 'action', 50, preset('overnight', 16)), study)
    state = engine.capture([])
    stopped = control(tmp_path, 'first')
    calls = []
    def observe(*args):
        calls.append(list(args[2]))
        result = fake_observe(*args)
        if len(calls) == 1:
            stopped.request()
        return result
    monkeypatch.setattr(base, 'observe', observe)
    directory = tmp_path/'evaluation'
    with continuous.checkpoint_stop_guard(stopped):
        with pytest.raises(storage.SessionFinished):
            storage.evaluate_cell(engine, state, study['tasks']['development'], 1., directory, study)
    assert (directory/'chunk_0000.json').exists()
    assert not (directory/'chunk_0016.json').exists()
    with continuous.checkpoint_stop_guard(control(tmp_path, 'resumed')):
        result = storage.evaluate_cell(engine, state, study['tasks']['development'], 1., directory, study)
    assert len(calls) == 2 and len(calls[0]) == 16 and len(calls[1]) == 8
    assert len(result['per_task']) == 24


def test_worker_has_no_deadline_and_stop_does_not_kill_inflight_work(tmp_path, monkeypatch):
    class Control:
        run_id = 'run'
        owner = {'pid': 123, 'start_ticks': 'ticks'}
        def check(self):
            pass
    commands, calls = [], []
    class Process:
        def __init__(self, cmd, **kwargs):
            commands.append(cmd)
        def wait(self, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(commands[0], timeout)
            return 75
        def terminate(self):
            pytest.fail('A graceful stop must not kill the in-flight transaction')
    monkeypatch.setattr(continuous.subprocess, 'Popen', Process)
    with pytest.raises(continuous.GracefulStop):
        continuous.run_worker(tmp_path, 'train', Control(), arm='action', seed=60, target=10)
    assert '--deadline' not in commands[0]
    assert 'run_continuous_study.py' in commands[0]
    assert calls == [1., 1.]


def test_worker_errors_are_reported_without_automatic_retry(tmp_path, monkeypatch):
    class Control:
        run_id = 'run'
        owner = {'pid': 123, 'start_ticks': 'ticks'}
        def check(self):
            pass
    calls = []
    class Process:
        def __init__(self, *args, **kwargs):
            calls.append(args)
        def wait(self, timeout):
            return 1
    monkeypatch.setattr(continuous.subprocess, 'Popen', Process)
    with pytest.raises(RuntimeError, match='status 1'):
        continuous.run_worker(tmp_path, 'prepare', Control())
    assert len(calls) == 1


def test_continuous_cli_has_no_session_or_total_cap():
    args = continuous.parser().parse_args([])
    assert args.study == 'long' and args.deadline is None
    assert not hasattr(args, 'session_hours') and not hasattr(args, 'total_hours')


def test_continuous_controller_is_outside_existing_scientific_fingerprint():
    from benchmarks.allocation_study.protocol import code_manifest
    paths = code_manifest()['files']
    assert 'benchmarks/continuous_study.py' not in paths
    assert 'run_continuous_study.py' not in paths
    assert 'benchmarks/allocation_study/engine.py' in paths
    manifest = continuous.controller_manifest()
    assert len(manifest) == 2 and all(len(value) == 64 for value in manifest.values())


@pytest.mark.skipif(os.name == 'nt', reason='Linux worker process identities')
@pytest.mark.parametrize('reason', ['stop_requested', 'owner_exited'])
def test_cancelled_worker_never_initializes_the_model(tmp_path, monkeypatch, reason):
    request = control(tmp_path)
    if reason == 'stop_requested':
        request.request()
    else:
        monkeypatch.setattr(continuous, 'owner_alive', lambda owner: False)
    def unexpected_worker(*args):
        pytest.fail('A cancelled worker must not load the model or touch CUDA')
    monkeypatch.setattr(continuous.frozen, 'worker', unexpected_worker)
    monkeypatch.chdir(continuous.ROOT)
    assert continuous.main(['--root', str(tmp_path), '--worker', 'prepare', '--run-id', request.run_id,
        '--owner-pid', str(request.owner['pid']), '--owner-start', request.owner['start_ticks']]) == 75


@pytest.mark.skipif(os.name == 'nt', reason='Linux report writer locks')
def test_cli_and_progress_report_writers_cannot_overlap(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    from benchmarks.allocation_study import reporting
    active, peak, writes = 0, 0, []
    count_lock = threading.Lock()
    def writer(root, study, **options):
        nonlocal active, peak
        with count_lock:
            active += 1
            peak = max(peak, active)
        time.sleep(.01)
        write_json(root/'results.json', study)
        writes.append(study['index'])
        with count_lock:
            active -= 1
    monkeypatch.setattr(reporting, 'report', writer)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: continuous.publish_report(tmp_path, {'index': i}), range(12)))
    assert peak == 1
    assert sorted(writes) == list(range(12))
    assert json.loads((tmp_path/'results.json').read_text())['index'] == writes[-1]
    assert not (tmp_path/'results.json.tmp').exists()


@pytest.mark.skipif(os.name == 'nt', reason='Linux controller and report lifecycle')
def test_secondary_reporting_failure_preserves_original_failure(tmp_path, monkeypatch):
    from benchmarks.allocation_study import protocol
    from benchmarks.confidence.protocol import digest
    draft = {'identity': 'study', 'design': {'stage': 'overnight'}}
    monkeypatch.setattr(continuous.frozen, 'definition_for', lambda *args: draft)
    monkeypatch.setattr(protocol, 'verify_sources', lambda *args: None)
    monkeypatch.setattr(continuous, 'require_idle_gpu', lambda: None)
    for name in ('profile', 'replay'):
        write_json(tmp_path/'preparation'/f'{name}.json', {})
    study = {'definition_identity': 'study'}
    study['identity'] = digest(study)
    write_json(tmp_path/'experiment.json', study)
    def failed_qualification(*args):
        raise ValueError('original qualification failure')
    def failed_report(*args, **kwargs):
        raise RuntimeError('secondary report failure')
    monkeypatch.setattr(continuous.frozen, 'qualification', failed_qualification)
    monkeypatch.setattr(continuous, 'publish_report', failed_report)
    with pytest.raises(ValueError, match='original qualification failure'):
        continuous.run(continuous.parser().parse_args([]), tmp_path)
    status = json.loads((tmp_path/'system_run.json').read_text())
    assert status['status'] == 'failed'
    assert status['error'] == 'original qualification failure'
    assert status['report_error'] == 'RuntimeError: secondary report failure'
    assert status == json.loads(next((tmp_path/'continuous_sessions').glob('*.json')).read_text())


@pytest.mark.skipif(os.name == 'nt', reason='Linux signal handlers')
def test_real_sigterm_requests_a_saved_boundary_stop(tmp_path):
    import signal
    request = control(tmp_path)
    previous = signal.getsignal(signal.SIGTERM)
    with continuous.stop_signals(request):
        os.kill(os.getpid(), signal.SIGTERM)
        assert request.requested
        with pytest.raises(continuous.GracefulStop):
            request.check()
    assert signal.getsignal(signal.SIGTERM) == previous
