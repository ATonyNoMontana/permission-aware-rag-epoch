"""Fault injection: leakage of EPOCH when a fraction of permission changes fails to bump its version."""
from common import *
import pandas as pd
from parag import replay_history, bootstrap_ci

p = base_parser(__doc__); p.add_argument("--n-rev", type=int, default=60); p.add_argument("--qpd", type=int, default=100)
p.add_argument("--probs", type=float, nargs="+", default=[1.0, 0.99, 0.95, 0.9, 0.75, 0.5])
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd; rem = H.events[~H.events["add"]].sample(frac=1.0, random_state=1)
rng = np.random.RandomState(5); cases = []
for _, r in rem.iterrows():
    if len(cases) >= a.n_rev: break
    u, g, tr = r["LOGIN"], int(r["g"]), r["T"]; t0 = tr - pd.Timedelta(days=span / 2); st = H.state_at(t0)
    if u in st.index and bool(st.loc[u].values[g]):
        cases.append((u, st.loc[u].values.astype(bool), H.window_events(t0, t0 + pd.Timedelta(days=span), c.n_queries), rng.permutation(c.n_groups)))
print("revocations:", len(cases)); out = {}
for m in ("EPOCHG", "EPOCHU"):
    for pr in a.probs:
        L = np.array([replay_history(c, m, u, s0, ev, 0, perm, k=a.k, b=a.batch, drop=0, bump_prob=pr, seed=i)[:, 1].sum()
                      for i, (u, s0, ev, perm) in enumerate(cases)])
        lo, hi = bootstrap_ci(L); out[f"{m}|{pr}"] = dict(leaks=L.mean(), ci=[lo, hi], with_leak=float(np.mean(L > 0)))
        print(f"  {m:7s} bump probability {pr:4.2f}: leaks/revocation {L.mean():7.2f} [{lo:.1f},{hi:.1f}] | with leak {np.mean(L>0):4.0%}")
save_json("missed_bumps.json", out)
