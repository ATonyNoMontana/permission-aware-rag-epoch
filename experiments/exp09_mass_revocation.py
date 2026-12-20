"""Stress test: a user loses ALL rights at once (offboarding) in the middle of the window."""
from common import *
import pandas as pd
from parag import replay_history, bootstrap_ci

p = base_parser(__doc__); p.add_argument("--n-users", type=int, default=40); p.add_argument("--qpd", type=int, default=100)
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd; t0 = H.events["T"].quantile(0.5); t1 = t0 + pd.Timedelta(days=span)
st = H.state_at(t0); users = [u for u in st.index if u in H.heavy and st.loc[u].values.sum() >= c.n_groups // 2][:a.n_users]
rng = np.random.RandomState(3); mid = c.n_queries // 2
meths = [("LIVE", "LIVE", 0), ("TTL 1d", "TTL", a.qpd), ("TTL 7d", "TTL", 7 * a.qpd), ("EPOCH-S", "EPOCHS", 0), ("EPOCH-G", "EPOCHG", 0), ("EPOCH-U", "EPOCHU", 0)]
res = {lab: [] for lab, _, _ in meths}
for u in users:
    ev = H.window_events(t0, t1, c.n_queries)
    ev.setdefault(mid, []).extend((g, u, False) for g in range(c.n_groups))       # offboarding: every right removed at once
    perm = rng.permutation(c.n_groups); s0 = st.loc[u].values.astype(bool)
    for lab, m, T in meths:
        A = replay_history(c, m, u, s0, ev, T, perm, k=a.k, b=a.batch, drop=0)
        res[lab].append((A[mid:, 1].sum(), A[:, 0].mean()))
print("offboarded users:", len(users)); out = {}
for lab, _, _ in meths:
    L = np.array(res[lab]); lo, hi = bootstrap_ci(L[:, 0])
    out[lab] = dict(leaks=L[:, 0].mean(), ci=[lo, hi], with_leak=float(np.mean(L[:, 0] > 0)), calls=L[:, 1].mean())
    print(f"  {lab:8s} leaked docs after offboarding {L[:,0].mean():8.1f} [{lo:.1f},{hi:.1f}] | with leak {np.mean(L[:,0]>0):4.0%} | calls/query {L[:,1].mean():5.1f}")
save_json("mass_revocation.json", out)
