import hashlib
import json
import sys

import pytest

from run_adaptation_diagnostic import frozen_command, linux_path
from benchmarks.nonstationary.forked.protocol import fingerprint
from benchmarks.nonstationary.forked.runner import historical_plan, verify_plan


def test_windows_workspace_paths_are_forwarded_as_linux_paths():
    assert linux_path(r'C:\Users\Someone\Research Project') == '/mnt/c/Users/Someone/Research Project'


def test_launcher_selects_verified_frozen_code_and_rejects_edits(tmp_path):
    run = tmp_path/'run';runtime = run/'runtime';runtime.mkdir(parents=True)
    entrypoint = runtime/'run_adaptation_diagnostic.py';entrypoint.write_text('# frozen')
    (run/'experiment.json').write_text(json.dumps({'identity': 'test', 'source': '/original/source'}))
    (runtime/'runtime_manifest.json').write_text(json.dumps({'diagnostic_identity': 'test',
        'files': {entrypoint.name: hashlib.sha256(entrypoint.read_bytes()).hexdigest()}}))
    command = frozen_command(['--root', str(run), '--report-only'], tmp_path)
    assert command[:3] == [sys.executable, '-u', str(entrypoint)]
    assert command[-1] == '--report-only' and '/original/source' in command
    entrypoint.write_text('# changed')
    with pytest.raises(ValueError, match='runtime was changed'):
        frozen_command(['--root', str(run)], tmp_path)
    assert frozen_command(['--root', str(tmp_path/'new')], tmp_path) is None


def test_historical_analysis_requires_original_definition_and_evidence_but_not_live_code(tmp_path, monkeypatch):
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked import runner
    from benchmarks.nonstationary.forked.state import file_digest
    body = {'protocol': {'eta': .02}, 'code_sha256': 'original-code', 'initial_adapter': '/no-longer-needed-for-analysis'}
    body['identity'] = fingerprint(body)
    write_json(tmp_path/'experiment.json', body)
    write_json(tmp_path/'preparation/evidence.json', {'passed': True})
    plan = {**body, 'preparation_artifacts': {'preparation/evidence.json': file_digest(tmp_path/'preparation/evidence.json')}}
    write_json(tmp_path/'plan.json', plan)
    monkeypatch.setattr(runner, 'code_digest', lambda: 'new-code')
    assert historical_plan(tmp_path) == plan
    with pytest.raises(ValueError, match='current experiment'):
        verify_plan(tmp_path, body)
    write_json(tmp_path/'preparation/evidence.json', {'passed': False})
    with pytest.raises(ValueError, match='evidence or shared fork changed'):
        historical_plan(tmp_path)
