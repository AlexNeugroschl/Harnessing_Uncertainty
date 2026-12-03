import json
from types import SimpleNamespace

import pytest

from benchmarks.artifacts import write_json
from run_research_followup import diagnostic_ready


def test_followup_waits_for_all_seeds_and_never_runs_after_an_interruption(tmp_path, monkeypatch):
    from benchmarks.nonstationary import adaptation_diagnostic
    assert not diagnostic_ready(tmp_path)
    write_json(tmp_path/'system_run.json', {'status': 'running', 'identity': 'test'})
    assert not diagnostic_ready(tmp_path)
    with pytest.raises(ValueError, match='definition changed'):
        diagnostic_ready(tmp_path, 'other')
    write_json(tmp_path/'system_run.json', {'status': 'interrupted_or_deadline', 'identity': 'test'})
    with pytest.raises(RuntimeError, match='incomplete evidence'):
        diagnostic_ready(tmp_path)
    write_json(tmp_path/'experiment.json', {'identity': 'test', 'protocol': {'seeds': [10, 11, 12]}})
    write_json(tmp_path/'system_run.json', {'status': 'complete', 'identity': 'test'})
    calls = []
    monkeypatch.setattr(adaptation_diagnostic, 'verify_completed', lambda directory, experiment: calls.append(directory.name))
    assert diagnostic_ready(tmp_path)
    assert calls == ['s10', 's11', 's12']
