"""Replay real remove_access events: how many documents does each method leak right after a revocation?"""
from common import *
import pandas as pd
from parag import replay_history, bootstrap_ci

p = base_parser(__doc__); p.add_argument("--n-rev", type=int, default=120); p.add_argument("--qpd", type=int, default=100)
p.add_argument("--seed", type=int, default=1); p.add_argument("--out", default="revocation_replay.json")
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd
rem = H.events[~H.events["add"]].sample(frac=1.0, random_state=a.seed)
meths = [("LIVE", "LIVE", 0), ("TTL 1d", "TTL", a.qpd), ("TTL 7d", "TTL", 7 * a.qpd), ("TTL 30d", "TTL", 30 * a.qpd),
         ("EPOCH-S", "EPOCHS", 0), ("EPOCH-G", "EPOCHG", 0), ("EPOCH-U", "EPOCHU", 0)]
rng = np.random.RandomState(5); stats = {lab: [] for lab, _, _ in meths}; used = 0
for _, r in rem.iterrows():
    if used >= a.n_rev: break
    u, g, tr = r["LOGIN"], int(r["g"]), r["T"]
    t0 = tr - pd.Timedelta(days=span / 2); t1 = t0 + pd.Timedelta(days=span)   # removal in the middle of the window
    st = H.state_at(t0)
    if u not in st.index or not bool(st.loc[u].values[g]): continue            # user must hold the right before the removal
    ev = H.window_events(t0, t1, c.n_queries)
    perm = rng.permutation(c.n_groups); st0 = st.loc[u].values.astype(bool); used += 1
    for lab, m, T in meths:
        A = replay_history(c, m, u, st0, ev, T, perm, k=a.k, b=a.batch, drop=0)   # drop=0: keep the revocation window
        stats[lab].append((A[:, 1].sum(), A[:, 0].mean()))
print("real revocations replayed:", used)
out = {}
for lab, _, _ in meths:
    L = np.array(stats[lab]); lk = bootstrap_ci(L[:, 0]); cl = bootstrap_ci(L[:, 1])
    out[lab] = dict(leaks=L[:, 0].mean(), leaks_ci=lk, with_leak=float(np.mean(L[:, 0] > 0)), calls=L[:, 1].mean(), calls_ci=cl)
    print(f"  {lab:8s} leaks/revocation {L[:,0].mean():7.2f} [{lk[0]:.1f},{lk[1]:.1f}] | with leak {np.mean(L[:,0]>0):4.0%}"
          f" | calls/query {L[:,1].mean():5.1f} [{cl[0]:.1f},{cl[1]:.1f}]")
out["n_revocations"] = used
save_json(a.out, out)
