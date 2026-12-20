"""Base-paper-style evaluation: simulated permission profiles (group rights + per-document exceptions)."""
from common import *
from parag import simulate_profiles
from parag.simulate import make_profile, summarize

p = base_parser(__doc__); p.add_argument("--ev", type=float, default=0.01, help="policy-change probability per query")
p.add_argument("--users", type=int, default=3); p.add_argument("--warm", type=int, default=100)
a = p.parse_args(); c = get_corpus(a)
runs = [("B0 (base paper)", "B0", 0, False), ("LIVE fill-to-k", "LIVE", 0, True), ("TTL T=50", "TTL", 50, True),
        ("TTL T=200", "TTL", 200, True), ("TTL T=600", "TTL", 600, True), ("EPOCH-S", "EPOCHS", 0, True), ("EPOCH-G", "EPOCHG", 0, True), ("EPOCH-U", "EPOCHU", 0, True)]
out = {}
for cov in (0.25, 0.5, 0.75):
    print(f"\ncoverage {cov} | policy-change prob {a.ev} | k={a.k}")
    for lab, m, ttl, fill in runs:
        R = np.mean([np.nanmean(simulate_profiles(c, m, *make_profile(c, cov, 100 + u), ttl=ttl, ev=a.ev, k=a.k, b=a.batch,
                                                  fill=fill, seed=u, warm=a.warm), axis=0) for u in range(a.users)], axis=0)
        out[f"{cov}|{lab}"] = dict(calls=R[0], leaks=R[1], recall=R[2], underfill=R[3])
        print(f"  {lab:16s} calls={R[0]:5.1f} leaks/query={R[1]:.3f} goldRecall={R[2]:.3f} underfill={R[3]:.2f}")
save_json("simulated_profiles.json", out)
