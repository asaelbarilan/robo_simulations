"""Evaluation-only disruption of the mapping from history to candidate identity.

Preserves legal observations and their multiset; does not emulate local sensing.
Independent RNG avoids consuming the policy's sampling stream.
"""
import numpy as np


def shuffled_candidate_histories(state, candidates, rng):
    candidates = np.asarray(candidates, dtype=int)
    assert candidates.ndim == 1 and len(set(candidates)) == len(candidates)
    state = np.asarray(state)
    assert state.ndim == 2 and np.all((candidates >= 0) & (candidates < len(state)))
    permutation = rng.permutation(len(candidates))
    result = state.copy()
    result[candidates] = state[candidates[permutation]]
    assert np.array_equal(result[candidates], state[candidates[permutation]])
    return result, int(np.count_nonzero(permutation != np.arange(len(candidates))))


def install_shuffled_selector(target, seed):
    original_sample = target.sample_policy
    rng = np.random.default_rng(seed)
    audit = dict(calls=0, reassigned_rows=0, candidate_rows=0)

    def sample(state, candidates=None):
        shuffled, reassigned = shuffled_candidate_histories(state, candidates, rng)
        audit['calls'] += 1
        audit['reassigned_rows'] += reassigned
        audit['candidate_rows'] += len(candidates)
        return original_sample(shuffled, candidates)

    target.sample_policy = sample
    return audit
