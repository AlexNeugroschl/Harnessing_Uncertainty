"""Descriptive, fixed-bin audits. Decision rows are not independent RL seeds."""
import numpy as np

from .method import arrays, allocate_bonus

EDGES = (0., .25, .5, .75, 1.)


def round_diagnostics(trajectories, measurements, cfg):
    novelty, token, action, tr, records = arrays(
        trajectories, measurements, cfg.advantage.entropy_eps)
    steps = [s for t in trajectories for s in t.steps]
    # Absent feedback is missing, not an observed nonfailure.
    known = np.asarray(['failed' in s.diagnostics for s in steps])
    failed = np.asarray([bool(s.diagnostics.get('failed')) for s in steps])
    unchanged = np.concatenate([np.asarray(keys[1:]) == np.asarray(keys[:-1])
                               for keys in (t.key_seq('parsed') for t in trajectories)])
    events = {'novel': novelty.astype(bool), 'unchanged': unchanged,
        'revisit': novelty == 0, 'invalid_format': np.asarray([not s.valid for s in steps]),
        'failed_feedback': failed & known,
        'episode_success': np.asarray([trajectories[i].won for i in tr]),
        'probe_invalid_present': np.asarray([r['invalid_probes'] > 0 for r in records])}
    bins = {}
    for name, signal in (('action', action), ('token', token)):
        # Interior cut points: bins are [0,.25), [.25,.5), [.5,.75), [.75,1].
        index = np.searchsorted(EDGES[1:-1], signal, side='right')
        rows = []
        for number in range(4):
            mask = index == number
            rows.append({'count': int(mask.sum()), 'feedback_known': int((mask & known).sum()),
                **{key: int((value & mask).sum()) for key, value in events.items()}})
        bins[name] = rows
    hypothetical = allocate_bonus(novelty, action, tr, .005)
    positive = hypothetical[novelty == 1]
    baseline = .005*novelty
    # Quantifies whether the allocation intervention meaningfully differs from
    # uniform; constant uncertainty within an episode yields no difference.
    return {'edges': list(EDGES), 'signals': bins, 'steps': len(steps),
        'novel_steps': int(novelty.sum()),
        'allocation_abs_difference_sum': float(np.abs(hypothetical-baseline).sum()),
        'allocation_coefficient_min': float(positive.min()/.005) if len(positive) else None,
        'allocation_coefficient_max': float(positive.max()/.005) if len(positive) else None,
        'note': 'Observable transition and trajectory associations, not calibrated confidence or causal task progress.'}


def aggregate_seed_diagnostics(metrics):
    """Combine counts within one training seed; never manufacture step CIs."""
    available = [r['mechanism'] for r in metrics if 'mechanism' in r]
    if not available:
        return None
    if len(available) != len(metrics):
        raise ValueError('A branch has incomplete mechanism diagnostics')
    signals = {}
    for signal in ('action', 'token'):
        rows = []
        for number in range(4):
            totals = {key: sum(row['signals'][signal][number][key] for row in available)
                      for key in available[0]['signals'][signal][number]}
            rows.append({**totals, 'rates': {
                key: totals[key]/denominator if denominator else None
                for key in totals if key not in ('count', 'feedback_known')
                for denominator in [totals['feedback_known'] if key == 'failed_feedback' else totals['count']]}})
        signals[signal] = rows
    return {'edges': list(EDGES), 'signals': signals,
        'steps': sum(row['steps'] for row in available),
        'novel_steps': sum(row['novel_steps'] for row in available),
        'allocation_abs_difference_sum': sum(row['allocation_abs_difference_sum'] for row in available)}
