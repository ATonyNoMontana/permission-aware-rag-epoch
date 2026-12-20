"""Real Amazon access history replayed while a user queries at a given rate (queries per day)."""
from common import *
import pandas as pd
from parag import replay_history

p = base_parser(__doc__); p.add_argument("--band", type=float, default=0.5, help="target permission coverage of the chosen users")
p.add_argument("--users", type=int, default=3); p.add_argument("--rates", type=int, nargs="+", default=[10, 100, 1000])
a = p.parse_args(); c = get_corpus(a); H = AccessHistory(a.history, n_groups=c.n_groups)
out = {}
for qpd in a.rates:
    span = c.n_queries / qpd
    meths = [("LIVE", "LIVE", 0), ("TTL 1d", "TTL", qpd), ("TTL 7d", "TTL", 7 * qpd), ("TTL 30d", "TTL", 30 * qpd),
             ("EPOCH-S", "EPOCHS", 0), ("EPOCH-G", "EPOCHG", 0), ("EPOCH-U", "EPOCHU", 0)]
    rng = np.random.RandomState(1); res = {lab: [] for lab, _, _ in meths}; evd = []
    for q in (0.3, 0.5, 0.7):
        t0 = H.events["T"].quantile(q); t1 = t0 + pd.Timedelta(days=span)
        ev = H.window_events(t0, t1, c.n_queries); evd.append(H.n_events(t0, t1) / span)
        st = H.state_at(t0); cov = st.mean(axis=1); cand = [u for u in cov.index if u in H.heavy]
        for u in sorted(cand, key=lambda u: abs(cov[u] - a.band))[:a.users]:
            perm = rng.permutation(c.n_groups); st0 = st.loc[u].values.astype(bool)
            for lab, m, T in meths:
                res[lab].append(np.nanmean(replay_history(c, m, u, st0, ev, T, perm, k=a.k, b=a.batch), axis=0))
    print(f"\nqueries/day={qpd} | pool events/day={np.mean(evd):.0f} | coverage~{a.band}")
    out[str(qpd)] = {}
    for lab, _, _ in meths:
        A = np.array(res[lab]); R = A.mean(axis=0)
        out[str(qpd)][lab] = dict(calls=R[0], leaks=R[1], recall=R[2])
        print(f"  {lab:8s} calls={R[0]:5.1f} leaks={R[1]:.4f} recall={R[2]:.3f}")
save_json("sensitivity_query_rate.json", out)
