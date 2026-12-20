"""Safety invariant: version-bound caches never leak when every change bumps a version."""
import numpy as np
import pytest
from parag import synthetic_corpus, replay_history, simulate_profiles
from parag.simulate import make_profile


def _random_events(rng, n_q, G, n, user="me"):
    ev = {}
    for _ in range(n):
        ev.setdefault(int(rng.randint(n_q)), []).append((int(rng.randint(G)), user if rng.rand() < 0.5 else "other", bool(rng.rand() < 0.5)))
    return ev


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("method", ["LIVE", "EPOCHS", "EPOCHG", "EPOCHU"])
def test_no_leak_under_random_revocations(seed, method):
    c = synthetic_corpus(n_docs=400, n_questions=250, n_groups=10, n_candidates=30, seed=seed)
    rng = np.random.RandomState(100 + seed)
    ev = _random_events(rng, c.n_queries, c.n_groups, n=150)
    st0 = rng.rand(c.n_groups) < 0.5; perm = rng.permutation(c.n_groups)
    out = replay_history(c, method, "me", st0, ev, 0, perm, drop=0)
    assert out[:, 1].sum() == 0


@pytest.mark.parametrize("seed", range(5))
def test_ttl_can_leak(seed):
    c = synthetic_corpus(n_docs=400, n_questions=250, n_groups=10, n_candidates=30, seed=seed)
    rng = np.random.RandomState(200 + seed)
    ev = _random_events(rng, c.n_queries, c.n_groups, n=150)
    st0 = np.ones(c.n_groups, bool); perm = rng.permutation(c.n_groups)
    out = replay_history(c, "TTL", "me", st0, ev, 200, perm, drop=0)
    assert out[:, 1].sum() > 0              # a long TTL serves stale allow decisions


@pytest.mark.parametrize("method", ["LIVE", "EPOCHS", "EPOCHG", "EPOCHU"])
def test_profile_sim_no_leak(method):
    c = synthetic_corpus(n_docs=400, n_questions=250, n_groups=10, n_candidates=30, seed=1)
    aG, flip = make_profile(c, 0.5, 3)
    out = simulate_profiles(c, method, aG, flip, ev=0.05, seed=1, warm=0)
    assert out[:, 1].sum() == 0


def test_epoch_never_below_live_recall_and_cheaper():
    c = synthetic_corpus(n_docs=400, n_questions=400, n_groups=10, n_candidates=40, seed=2)
    rng = np.random.RandomState(5)
    ev = _random_events(rng, c.n_queries, c.n_groups, n=20)
    st0 = rng.rand(c.n_groups) < 0.5; perm = rng.permutation(c.n_groups)
    live = replay_history(c, "LIVE", "me", st0, ev, 0, perm, drop=0)
    epo = replay_history(c, "EPOCHU", "me", st0, ev, 0, perm, drop=0)
    assert epo[:, 0].mean() < live[:, 0].mean()                     # cheaper
    np.testing.assert_allclose(np.nan_to_num(epo[:, 2]), np.nan_to_num(live[:, 2]))   # same recall


def test_fill_to_k_reduces_underfill():
    c = synthetic_corpus(n_docs=600, n_questions=300, n_groups=10, n_candidates=40, seed=6)
    rng = np.random.RandomState(8)
    st0 = rng.rand(c.n_groups) < 0.4; perm = rng.permutation(c.n_groups)
    b0 = replay_history(c, "B0", "me", st0, {}, 0, perm, fill=False, drop=0)
    lv = replay_history(c, "LIVE", "me", st0, {}, 0, perm, fill=True, drop=0)
    assert lv[:, 3].mean() < b0[:, 3].mean()


def test_missed_version_bumps_break_the_guarantee():
    c = synthetic_corpus(n_docs=400, n_questions=250, n_groups=10, n_candidates=30, seed=9)
    rng = np.random.RandomState(11)
    ev = _random_events(rng, c.n_queries, c.n_groups, n=150)
    st0 = np.ones(c.n_groups, bool); perm = rng.permutation(c.n_groups)
    ok = replay_history(c, "EPOCHU", "me", st0, ev, 0, perm, drop=0, bump_prob=1.0)
    bad = replay_history(c, "EPOCHU", "me", st0, ev, 0, perm, drop=0, bump_prob=0.5, seed=1)
    assert ok[:, 1].sum() == 0 and bad[:, 1].sum() > 0
