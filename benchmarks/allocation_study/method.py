"""Observable action disagreement and bounded, counterfactually equal bonus mass."""
from collections import Counter
import math
import re

import numpy as np

from empg.advantages import normalize_entropy
from empg.curiosity import episodic_counts
from empg.prompts import parse_action

ARMS = ('grpo', 'empg', 'covgpo', 'uniform', 'token', 'action', 'shuffled', 'inverse')
PILOT_ARMS = ('uniform', 'token', 'action', 'shuffled')
LONG_CONTRASTS = (('action', 'uniform', 'primary'),
    ('action', 'empg', 'secondary'), ('action', 'token', 'secondary'),
    ('action', 'shuffled', 'secondary'), ('action', 'inverse', 'secondary'),
    ('action', 'covgpo', 'secondary'), ('empg', 'grpo', 'secondary'))


def canonical_action(text, parser='verl'):
    action, valid = parse_action(text, parser)
    if not valid:
        return '<invalid>'
    action = re.sub(r'\s+', ' ', action.strip().lower())
    # Only the environment's documented placement aliases are merged. Object,
    # receptacle and instance identifiers remain part of the decision.
    match = re.fullmatch(r'(?:move|put) (.+?) (?:to|in/on|in|on) (.+)', action)
    return f'put {match[1]} to {match[2]}' if match else action or '<invalid>'


def action_entropy(actions):
    if len(actions) < 2:
        raise ValueError('Action disagreement requires at least two independent probes')
    probabilities = np.asarray(list(Counter(actions).values()), dtype=np.float64)/len(actions)
    return float(-(probabilities*np.log(probabilities)).sum()/math.log(len(actions)))


def allocate_bonus(novelty, uncertainty, trajectories, weight, *, shuffle_rng=None):
    """b_it = eta*N_i*n_it*(1+u_it)/sum_s n_is*(1+u_is).

    N_i counts first visits in episode i. On the same observed trajectory every
    allocation has total eta*N_i. Per novel step the coefficient is bounded by
    eta/2 and 2*eta. All-zero novelty produces exactly zero. Shuffling preserves
    the complete multiset of bonuses among that episode's novel steps.
    """
    n, u, tr = np.asarray(novelty), np.asarray(uncertainty), np.asarray(trajectories)
    if (n.ndim != 1 or u.shape != n.shape or tr.shape != n.shape
            or not np.issubdtype(tr.dtype, np.integer) or np.any(tr < 0)
            or not np.isfinite(u).all() or np.any((u < 0) | (u > 1))
            or np.any((n != 0) & (n != 1)) or not math.isfinite(weight) or weight < 0):
        raise ValueError('Invalid aligned novelty, uncertainty, trajectory IDs or coefficient')
    result = np.zeros(len(n), dtype=np.float64)
    for trajectory in np.unique(tr):
        indices = np.flatnonzero((tr == trajectory) & (n == 1))
        if len(indices):
            values = 1.+u[indices]
            result[indices] = weight*len(indices)*values/values.sum()
            if shuffle_rng is not None:
                result[indices] = shuffle_rng.permutation(result[indices])
    expected = weight*np.bincount(tr, weights=n) if len(tr) else np.zeros(0)
    actual = np.bincount(tr, weights=result) if len(tr) else np.zeros(0)
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise RuntimeError('Counterfactual curiosity mass changed')
    return result


def arrays(trajectories, measurements, entropy_eps):
    occurrences = Counter()
    steps, records = [], []
    for trajectory in trajectories:
        occurrence = occurrences[trajectory.task]
        occurrences[trajectory.task] += 1
        for turn, step in enumerate(trajectory.steps, 1):
            record = measurements[(trajectory.task, occurrence, turn)]
            if record['prompt_ids'] != step.prompt_ids or record['response_ids'] != step.response_ids:
                raise ValueError('Diagnostic probes do not belong to the executed response')
            steps.append(step)
            records.append(record)
    lengths = [len(t.steps) for t in trajectories]
    tr = np.repeat(np.arange(len(trajectories), dtype=np.int64), lengths)
    novelty = np.concatenate([(c == 1).astype(float) for c in
        episodic_counts([t.key_seq('parsed') for t in trajectories])])
    token = normalize_entropy([s.entropy for s in steps], entropy_eps)
    action = np.asarray([r['action_entropy'] for r in records])
    return novelty, token, action, tr, records


def bonuses(trajectories, measurements, cfg, arm, iteration):
    if arm not in ARMS:
        raise ValueError('Unknown action-study condition')
    n, token, action, tr, _ = arrays(trajectories, measurements, cfg.advantage.entropy_eps)
    if arm == 'covgpo':
        return coverage_fallback(trajectories, cfg)[0]
    if arm in ('grpo', 'empg'):
        return np.zeros(len(n))
    gate = np.zeros(len(n)) if arm == 'uniform' else token if arm == 'token' else action
    if arm == 'inverse':
        gate = 1.-action
    rng = (np.random.default_rng(np.random.SeedSequence([cfg.seed, iteration, 9187]))
           if arm == 'shuffled' else None)
    return allocate_bonus(n, gate, tr, cfg.advantage.curiosity.weight, shuffle_rng=rng)


def coverage_fallback(trajectories, cfg):
    """CovGPO's deployed advantage wrapper (arXiv:2607.22724v2, Alg. 2).

    Each response row inherits its episode's exact-observation coverage rate.
    Group keys, base rewards, row weighting and PPO loss remain those of local
    GRPO. Constants follow Table 5; this is a controlled local adaptation, not
    a reproduction of the paper's training budget or GiGPO results.

    The existing trainer adds and centers a supplied correction. Both the base
    and the desired vectors are centered over response rows within each group,
    so their difference has mean zero and that centering preserves this map.
    """
    from empg.advantages import compute_advantages
    lengths = np.asarray([len(t.steps) for t in trajectories])
    if not len(lengths) or np.any(lengths < 1) or cfg.advantage.method != 'grpo':
        raise ValueError('Coverage fallback requires nonempty GRPO trajectories')
    if cfg.train.reward_mode != 'step' or cfg.train.reward_source != 'success':
        raise ValueError('Coverage fallback is defined on the frozen step-success reward path')
    tr = np.repeat(np.arange(len(trajectories)), lengths)
    groups = np.asarray([t.group for t in trajectories])
    steps = [s for t in trajectories for s in t.steps]
    scores = np.asarray([cfg.train.success_reward*trajectories[i].won
                        - cfg.train.invalid_penalty*(not s.valid) for i, s in zip(tr, steps)])
    base = compute_advantages([t.reward for t in trajectories], groups, tr,
        [s.entropy for s in steps], cfg.advantage, step_rewards=scores)
    rates = []
    for trajectory in trajectories:
        # Exact raw observation strings, including the reset and terminal text.
        seen = {trajectory.init_keys['obs']}
        count = 0
        for step in trajectory.steps:
            count += step.obs not in seen
            seen.add(step.obs)
        rates.append(count/len(trajectory.steps))
    row_groups = groups[tr]
    masks = [row_groups == g for g in np.unique(groups)]
    eligible = [bool(np.max(np.abs(scores[m])) < 1e-3) for m in masks]
    fraction = float(np.mean(eligible))
    scale = .3*fraction
    desired = base.copy()
    active = 0
    for mask, admit in zip(masks, eligible):
        if not admit:
            continue
        coverage = np.asarray(rates)[tr[mask]]
        spread = coverage.std(ddof=0)
        desired[mask] = (scale*(coverage-coverage.mean())/(spread+1e-6)
                         if spread >= 1e-4 else 0.)
        active += spread >= 1e-4
    correction = desired-base
    if not np.isclose(correction.mean(), 0., atol=1e-12):
        raise RuntimeError('Coverage correction would change under trainer centering')
    return correction, {'eligible_group_fraction': fraction, 'effective_scale': scale,
        'active_groups': int(active), 'groups': len(masks), 'coverage_rates': rates}
