"""Robustness of the revocation replay: several seeds, three removal positions (start/middle/end of the window),
and sensitivity to k and the fill batch size. Writes results/robustness_<tag>.json."""
from common import *
import pandas as pd
from parag import replay_history, bootstrap_ci

p = base_parser(__doc__)
p.add_argument("--n-rev", type=int, default=40); p.add_argument("--qpd", type=int, default=100)
p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
p.add_argument("--positions", type=float, nargs="+", default=[0.1, 0.5, 0.9], help="fraction of the window before the removal")
p.add_argument("--tag", default="main")
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd
meths = [("LIVE", "LIVE", 0), ("TTL 1d", "TTL", a.qpd), ("TTL 7d", "TTL", 7 * a.qpd), ("EPOCH-S", "EPOCHS", 0),
         ("EPOCH-G", "EPOCHG", 0), ("EPOCH-U", "EPOCHU", 0)]


def run(seed, pos, k, b):
    rem = H.events[~H.events["add"]].sample(frac=1.0, random_state=seed)
    rng = np.random.RandomState(seed + 100); stats = {lab: [] for lab, _, _ in meths}; used = 0
    for _, r in rem.iterrows():
        if used >= a.n_rev: break
        u, g, tr = r["LOGIN"], int(r["g"]), r["T"]
        t0 = tr - pd.Timedelta(days=span * pos); t1 = t0 + pd.Timedelta(days=span)
        st = H.state_at(t0)
        if u not in st.index or not bool(st.loc[u].values[g]): continue
        ev = H.window_events(t0, t1, c.n_queries)
        perm = rng.permutation(c.n_groups); st0 = st.loc[u].values.astype(bool); used += 1
        for lab, m, T in meths:
            A = replay_history(c, m, u, st0, ev, T, perm, k=k, b=b, drop=0)
            stats[lab].append((A[:, 1].sum(), A[:, 0].mean()))
    res = {}
    for lab, _, _ in meths:
        L = np.array(stats[lab])
        res[lab] = dict(leaks=float(L[:, 0].mean()), with_leak=float(np.mean(L[:, 0] > 0)), calls=float(L[:, 1].mean()))
    return res, used


out = {}
def show(name, res, used):
    print(f"[{name}] n={used}")
    for lab, v in res.items():
        print(f"   {lab:8s} leaks {v['leaks']:8.2f} | with leak {v['with_leak']:4.0%} | calls {v['calls']:5.1f}")
    out[name] = res

for pos in a.positions:                                   # (1) seeds x removal position, k and batch as given
    agg = {lab: [] for lab, _, _ in meths}
    for s in a.seeds:
        res, used = run(s, pos, a.k, a.batch); show(f"pos={pos} seed={s}", res, used)
        for lab in agg: agg[lab].append(res[lab])
    out[f"pos={pos} mean over seeds"] = {lab: {kk: float(np.mean([r[kk] for r in v])) for kk in ("leaks", "with_leak", "calls")} for lab, v in agg.items()}
for k, b in [(3, 5), (10, 5), (5, 1), (5, 10)]:           # (2) sensitivity to k and batch size (middle, seed 1)
    res, used = run(1, 0.5, k, b); show(f"k={k} batch={b}", res, used)
save_json(f"robustness_{a.tag}.json", out)
