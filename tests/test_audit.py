"""EPOCH-A (randomized audit): same safety as EPOCH-G when bumps are correct, and never leaks more when bumps are missed."""
import numpy as np
import pytest
from parag import synthetic_corpus, replay_history
from test_safety import _random_events


def _case(seed):
    c = synthetic_corpus(n_docs=400, n_questions=250, n_groups=10, n_candidates=30, seed=seed)
    rng = np.random.RandomState(300 + seed)
    return c, _random_events(rng, c.n_queries, c.n_groups, n=150), rng.rand(c.n_groups) < 0.5, rng.permutation(c.n_groups)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("rho", [0.0, 0.05, 0.5, 1.0])
def test_no_leak_with_correct_bumps(seed, rho):
    c, ev, st0, perm = _case(seed)
    assert replay_history(c, "EPOCHA", "me", st0, ev, 0, perm, drop=0, audit=rho)[:, 1].sum() == 0


@pytest.mark.parametrize("seed", range(8))
def test_audit_zero_equals_epochg(seed):
    c, ev, st0, perm = _case(seed)
    a = replay_history(c, "EPOCHA", "me", st0, ev, 0, perm, drop=0, bump_prob=0.5, seed=seed, audit=0.0)
    g = replay_history(c, "EPOCHG", "me", st0, ev, 0, perm, drop=0, bump_prob=0.5, seed=seed)
    assert np.array_equal(a, g, equal_nan=True)


def test_full_audit_stops_missed_bump_leaks():
    c, ev, st0, perm = _case(0)
    leak = replay_history(c, "EPOCHG", "me", st0, ev, 0, perm, drop=0, bump_prob=0.0)[:, 1].sum()
    healed = replay_history(c, "EPOCHA", "me", st0, ev, 0, perm, drop=0, bump_prob=0.0, audit=1.0)[:, 1].sum()
    assert leak > 0 and healed == 0
