from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.action_study.method import canonical_action, action_entropy, allocate_bonus
from benchmarks.action_study.policy import ActionPolicy
from empg.policy import LLMPolicy


def text(action):
    return f'<think></think><action>{action}</action>'


def test_action_categories_preserve_objects_and_merge_only_placement_aliases():
    assert canonical_action(text('move mug 1 to desk 2')) == canonical_action(text('put mug 1 on desk 2'))
    assert canonical_action(text('move mug 2 to desk 2')) != canonical_action(text('move mug 1 to desk 2'))
    assert canonical_action('some malformed text') == '<invalid>'
    assert action_entropy(['a']*4) == 0.
    assert action_entropy(list('abcd')) == pytest.approx(1.)
    assert action_entropy(['a', 'a', 'b', 'b']) == pytest.approx(.5)
    with pytest.raises(ValueError):
        action_entropy(['a'])


def test_bonus_conservation_bounds_and_shuffle_preserve_each_episode():
    n = np.array([1, 0, 1, 1, 1, 1, 0, 0], dtype=float)
    u = np.array([0, .3, .4, 1, .2, .9, 0, 0])
    tr = np.array([0]*4+[1]*2+[2]*2)
    weighted = allocate_bonus(n, u, tr, .005)
    uniform = allocate_bonus(n, np.zeros(len(n)), tr, .005)
    shuffled = allocate_bonus(n, u, tr, .005, shuffle_rng=np.random.default_rng(0))
    for group in (0, 1, 2):
        mask = tr == group
        assert weighted[mask].sum() == pytest.approx(uniform[mask].sum(), abs=1e-14)
        np.testing.assert_allclose(sorted(weighted[mask]), sorted(shuffled[mask]), atol=1e-14)
    assert np.all(weighted[n == 0] == 0)
    assert np.all((weighted[n == 1] >= .0025) & (weighted[n == 1] <= .01))
    assert weighted[3] > weighted[0]
    assert not np.array_equal(weighted, shuffled)


@pytest.mark.parametrize('change', [
    {'novelty': [2]}, {'uncertainty': [float('nan')]}, {'uncertainty': [-.1]},
    {'trajectories': [-1]}, {'trajectories': [.5]}, {'weight': -.2},
])
def test_invalid_bonus_inputs_rejected(change):
    kwargs = dict(novelty=[1], uncertainty=[.5], trajectories=[0], weight=.005)
    kwargs.update(change)
    with pytest.raises(ValueError):
        allocate_bonus(**kwargs)


def fake_policy():
    p = ActionPolicy.__new__(ActionPolicy)
    p.cfg = SimpleNamespace(temperature=1.)
    p._in_generation = True
    p._request_context = ((('task', 0), ('task', 1)), 1)
    p._sampling_seed, p._sampling_calls = 13, 0
    p.probes_enabled = True
    p.clear_measurements()
    p.truncated = lambda _: False
    return p


def test_probes_do_not_choose_actions_or_advance_executed_stream(monkeypatch):
    calls = []
    def generate(self, prompts, greedy=False):
        seeds = self.request_seeds(len(prompts))
        calls.append((self._request_context, seeds))
        self._sampling_calls += 1
        return [[1] for _ in prompts], [[s % 7+2] for s in seeds], [text('go to desk '+str(s % 3)) for s in seeds]
    monkeypatch.setattr(LLMPolicy, 'generate', generate)
    plain, probed = fake_policy(), fake_policy()
    plain.probes_enabled = False
    expected = plain.generate(['p', 'p'])
    actual = probed.generate(['p', 'p'])
    assert actual == expected
    assert probed._sampling_calls == plain._sampling_calls == 1
    assert len(probed.measurements) == 2
    assert len(calls[-1][1]) == 8
    assert not set(calls[-1][1]) & set(calls[-2][1])
    assert probed._request_context == plain._request_context
    for record in probed.measurements.values():
        assert len(record['probe_response_ids']) == 4
    with probed.without_probes():
        assert not probed.probes_enabled
    assert probed.probes_enabled
