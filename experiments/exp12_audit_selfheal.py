"""EPOCH-A: randomized audit that self-heals when version bumps are missed (assumption A1 violated).

Compares EPOCH-G (no audit) with EPOCH-A at several audit rates under fault injection, reporting leaked documents per
revocation, the fraction of revocations with a leak, and the extra IAM calls per query that the audit costs."""
from common import *
import pandas as pd
from parag import replay_history, bootstrap_ci

p = base_parser(__doc__); p.add_argument("--n-rev", type=int, default=60); p.add_argument("--qpd", type=int, default=100)
p.add_argument("--probs", type=float, nargs="+", default=[0.95, 0.75, 0.5])
p.add_argument("--audits", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.1, 0.2])
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd; rem = H.events[~H.events["add"]].sample(frac=1.0, random_state=1)
rng = np.random.RandomState(5); cases = []
for _, r in rem.iterrows():
    if len(cases) >= a.n_rev: break
    u, g, tr = r["LOGIN"], int(r["g"]), r["T"]; t0 = tr - pd.Timedelta(days=span / 2); st = H.state_at(t0)
    if u in st.index and bool(st.loc[u].values[g]):
        cases.append((u, st.loc[u].values.astype(bool), H.window_events(t0, t0 + pd.Timedelta(days=span), c.n_queries), rng.permutation(c.n_groups)))
print("revocations:", len(cases)); out = {}
for pr in a.probs:
    for rho in a.audits:
        m = "EPOCHG" if rho == 0 else "EPOCHA"
        R = [replay_history(c, m, u, s0, ev, 0, perm, k=a.k, b=a.batch, drop=0, bump_prob=pr, seed=i, audit=rho)
             for i, (u, s0, ev, perm) in enumerate(cases)]
        L = np.array([r[:, 1].sum() for r in R]); C = float(np.mean([r[:, 0].mean() for r in R]))
        lo, hi = bootstrap_ci(L)
        out[f"{pr}|{rho}"] = dict(method=m, leaks=L.mean(), ci=[lo, hi], with_leak=float(np.mean(L > 0)), calls=C)
        print(f"bump prob {pr:4.2f} audit {rho:4.2f} {m:6s}: leaks/revocation {L.mean():7.2f} [{lo:.1f},{hi:.1f}] | with leak {np.mean(L>0):4.0%} | calls/query {C:5.2f}")
save_json("audit_selfheal.json", out)
