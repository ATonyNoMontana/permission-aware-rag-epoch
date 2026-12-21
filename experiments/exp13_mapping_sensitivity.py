"""Sensitivity to the semi-synthetic pairing: the Amazon resource -> document group mapping is a random permutation.
Repeats the revocation replay with many different permutations (same revocations) and reports the spread of the
IAM-call savings of EPOCH-G and EPOCH-U over EPOCH-S and the leakage of every method. Use --corpus to run it on another dataset."""
from common import *
import pandas as pd
from parag import replay_history

p = base_parser(__doc__); p.add_argument("--n-rev", type=int, default=40); p.add_argument("--qpd", type=int, default=100)
p.add_argument("--n-maps", type=int, default=20); p.add_argument("--tag", default="hotpot")
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
span = c.n_queries / a.qpd; rem = H.events[~H.events["add"]].sample(frac=1.0, random_state=1); cases = []
for _, r in rem.iterrows():
    if len(cases) >= a.n_rev: break
    u, g, tr = r["LOGIN"], int(r["g"]), r["T"]; t0 = tr - pd.Timedelta(days=span / 2); st = H.state_at(t0)
    if u in st.index and bool(st.loc[u].values[g]):
        cases.append((u, st.loc[u].values.astype(bool), H.window_events(t0, t0 + pd.Timedelta(days=span), c.n_queries)))
meths = [("TTL 1d", "TTL", a.qpd), ("EPOCH-S", "EPOCHS", 0), ("EPOCH-G", "EPOCHG", 0), ("EPOCH-U", "EPOCHU", 0)]
res = {lab: [] for lab, _, _ in meths}; leak = {lab: [] for lab, _, _ in meths}
for mp in range(a.n_maps):
    perm = np.random.RandomState(1000 + mp).permutation(c.n_groups)
    for lab, m, T in meths:
        A = [replay_history(c, m, u, s0, ev, T, perm, k=a.k, b=a.batch, drop=0) for u, s0, ev in cases]
        res[lab].append(np.mean([x[:, 0].mean() for x in A])); leak[lab].append(np.mean([x[:, 1].sum() for x in A]))
    print("mapping", mp, {l: round(res[l][-1], 1) for l in res}, flush=True)
out = {"n_maps": a.n_maps, "n_rev": len(cases)}
for lab in res: out[lab] = dict(calls_mean=float(np.mean(res[lab])), calls_sd=float(np.std(res[lab], ddof=1)), leaks_mean=float(np.mean(leak[lab])), leaks_max=float(np.max(leak[lab])))
for lab in ("EPOCH-G", "EPOCH-U"):
    r = (np.array(res[lab]) / np.array(res["EPOCH-S"]) - 1) * 100
    out[lab + "_vs_S_pct"] = dict(mean=float(r.mean()), sd=float(r.std(ddof=1)), min=float(r.min()), max=float(r.max()))
print(json.dumps(out, indent=1, default=float)); save_json(f"mapping_sensitivity_{a.tag}.json", out)
