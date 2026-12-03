"""Counterfactual dose controls for entropy-gated state novelty.

Normalized policy entropy is a relative uncertainty proxy, not a calibrated
probability of error. These functions do not alter EMPG's gradient scaling or
future-clarity term. Match/shuffle controls preserve each trajectory's raw
intrinsic budget on the same observed rollout; budgets need not match across
independently trained policies, which can visit different states.
"""
import numpy as np


def gate_novelty(novelty, normalized_entropy, step_traj, mode='uncertain', *, rng=None):
    """Weight post-action novelty by current-step uncertainty, before centering.

    uncertain: c_t H_t
    matched: c_t sum(c H) / sum(c), computed separately for each trajectory
    shuffled: permute c_t H_t among that trajectory's first-visit steps

    The shuffled control requires binary first-visit novelty and an explicit,
    separate RNG so it cannot change task sampling or optimizer shuffling.
    """
    c = np.asarray(novelty, dtype=np.float64)
    h = np.asarray(normalized_entropy, dtype=np.float64)
    tr = np.asarray(step_traj)
    if (c.ndim != 1 or h.shape != c.shape or tr.shape != c.shape
            or not np.issubdtype(tr.dtype, np.integer) or np.any(tr < 0)
            or not np.isfinite(c).all() or not np.isfinite(h).all()
            or np.any((c < 0) | (c > 1)) or np.any((h < 0) | (h > 1))):
        raise ValueError('Novelty/entropy must be finite aligned vectors in [0,1], with nonnegative integer trajectory IDs')
    if mode not in ('uncertain', 'matched', 'shuffled'):
        raise ValueError('Unknown uncertainty gate control')
    raw = c*h
    if mode == 'uncertain':
        return raw
    if mode == 'shuffled' and (rng is None or np.any((c != 0) & (c != 1))):
        raise ValueError('Shuffled control requires first-visit novelty and a separate explicit RNG')
    result = np.zeros_like(raw)
    for trajectory in np.unique(tr):
        mask = tr == trajectory
        if mode == 'matched':
            total = c[mask].sum()
            if total:
                result[mask] = c[mask]*(raw[mask].sum()/total)
        else:
            indices = np.flatnonzero(mask & (c == 1))
            result[indices] = rng.permutation(raw[indices])
    return result
