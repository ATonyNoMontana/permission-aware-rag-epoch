"""The refactored library must reproduce the original exploratory code exactly."""
import numpy as np
import pytest
from parag import synthetic_corpus, replay_history, simulate_profiles
from parag.simulate import make_profile
from reference_impl import sim_real_ref, sim_profiles_ref


def _events(rng, n_q, G, users, n=60):
    ev = {}
    for _ in range(n):
        ev.setdefault(int(rng.randint(n_q)), []).append((int(rng.randint(G)), users[rng.randint(len(users))], bool(rng.rand() < 0.4)))
    return ev


@pytest.mark.parametrize("method,ref,ttl", [("B0", "B0", 0), ("LIVE", "LIVE", 0), ("TTL", "ALLOW", 40), ("EPOCHG", "EPOCHG", 0), ("EPOCHU", "EPOCHU", 0)])
def test_replay_matches_reference(method, ref, ttl):
    c = synthetic_corpus(n_docs=500, n_questions=300, n_groups=12, n_candidates=40, seed=3)
    rng = np.random.RandomState(1)
    users = ["u0", "u1", "u2"]
    ev = _events(rng, c.n_queries, c.n_groups, users)
    st0 = rng.rand(c.n_groups) < 0.5; perm = rng.permutation(c.n_groups)
    fill = method != "B0"
    new = replay_history(c, method, "u0", st0, ev, ttl, perm, fill=fill)
    old = sim_real_ref(ref, "u0", st0, ev, ttl, perm, c.questions, c.grp, c.rank, c.gold, c.n_groups)
    np.testing.assert_allclose(new, old, equal_nan=True)


@pytest.mark.parametrize("method,ref,ttl", [("B0", "B0", 0), ("LIVE", "LIVE", 0), ("TTL", "ALLOW", 50), ("EPOCHG", "EPOCHG", 0)])
def test_profiles_match_reference(method, ref, ttl):
    c = synthetic_corpus(n_docs=500, n_questions=300, n_groups=12, n_candidates=40, seed=4)
    aG, flip = make_profile(c, 0.5, 7)
    new = simulate_profiles(c, method, aG, flip, ttl=ttl, ev=0.02, fill=(method != "B0"), seed=2)
    old = sim_profiles_ref(ref, aG.copy(), flip, c.questions, c.grp, c.rank, c.gold, c.n_groups, T=ttl, ev=0.02, seed=2)
    np.testing.assert_allclose(new, old, equal_nan=True)
