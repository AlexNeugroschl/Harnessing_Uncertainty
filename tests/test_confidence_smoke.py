from copy import deepcopy
import json

import pytest

from benchmarks.artifacts import write_json
from benchmarks.confidence_smoke import ARMS, arm_config, finite_json, report
from benchmarks.nonstationary.forked.state import file_digest


def test_mechanism_arms_only_change_curiosity_and_names(tmp_path):
    from empg.config import config_dict
    configs = [config_dict(arm_config(arm, tmp_path, 101)) for arm in ARMS]
    for c in configs:
        assert c['benchmark'] == 'alfworld' and not c.get('nonstationary', {}).get('enabled', False)
        assert c['train']['iterations'] == 1 and c['train']['max_steps'] == 50
        assert c['policy']['temperature'] == 1. and c['policy']['top_p'] == 1.
        assert c['advantage']['method'] == 'empg' and c['advantage']['zeta'] == .05
    comparable = []
    for c in deepcopy(configs):
        c.pop('name');c['advantage'].pop('curiosity');comparable.append(c)
    assert all(c == comparable[0] for c in comparable)


def test_mechanism_result_has_standard_json_for_undefined_statistics():
    assert finite_json({'a': [float('nan'), float('inf'), 1.]}) == {'a': [None, None, 1.]}


def write_results(root):
    study = {'identity': 'test', 'arms': list(ARMS), 'interpretation': 'mechanism only'}
    for arm in ARMS:
        directory = root/'arms'/arm
        write_json(directory/'trace.json', {'same': True})
        write_json(directory/'result.json', {'identity': 'test', 'arm': arm,
            'runtime': {'vram_bytes': 8*2**30, 'device': 'test'},
            'initial_weights_sha256': 'weights', 'trajectory_sha256': 'rollouts',
            'metrics': {'curiosity_budget_by_trajectory': [.1, .2], 'intrinsic_effective_abs': .01},
            'artifacts': {'trace.json': file_digest(directory/'trace.json')}})
    return study


def test_mechanism_report_rejects_unpaired_rollouts_and_changed_artifacts(tmp_path):
    study = write_results(tmp_path)
    assert report(tmp_path, study)['complete']
    assert report(tmp_path, study)['mechanism_exercised']
    path = tmp_path/'arms/empg_cur_uncertain/result.json'
    data = json.loads(path.read_text());data['trajectory_sha256'] = 'different';write_json(path, data)
    with pytest.raises(RuntimeError, match='rollout data'):
        report(tmp_path, study)
    data['trajectory_sha256'] = 'rollouts';write_json(path, data)
    write_json(tmp_path/'arms/empg/trace.json', {'changed': True})
    with pytest.raises(ValueError, match='missing or changed'):
        report(tmp_path, study)


def test_mechanism_report_rejects_unequal_counterfactual_budgets(tmp_path):
    study = write_results(tmp_path)
    path = tmp_path/'arms/empg_cur_matched/result.json'
    data = json.loads(path.read_text());data['metrics']['curiosity_budget_by_trajectory'] = [.2, .4]
    write_json(path, data)
    with pytest.raises(RuntimeError, match='equal trajectory-level'):
        report(tmp_path, study)


def test_completed_zero_signal_check_is_not_reported_as_an_active_mechanism(tmp_path):
    study = write_results(tmp_path)
    for arm in ARMS:
        path = tmp_path/'arms'/arm/'result.json'
        data = json.loads(path.read_text());data['metrics']['intrinsic_effective_abs'] = 0.
        write_json(path, data)
    result = report(tmp_path, study)
    assert result['complete'] and not result['mechanism_exercised']
