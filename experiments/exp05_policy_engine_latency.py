"""Measure a real local policy engine (Casbin) and convert IAM call counts into time per query."""
from common import *
import subprocess, time

p = argparse.ArgumentParser(); p.add_argument("--users", type=int, default=2000); p.add_argument("--groups", type=int, default=20)
p.add_argument("--n", type=int, default=3000)
a = p.parse_args()
try:
    import casbin
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "casbin"])
    try: import casbin
    except Exception: casbin = None
rng = np.random.RandomState(0)
pol = [(f"u{u}", f"g{g}") for u in range(a.users) for g in range(a.groups) if rng.rand() < 0.5]
qs_ = [(f"u{rng.randint(a.users)}", f"g{rng.randint(a.groups)}") for _ in range(a.n)]
if casbin is not None:
    open("m.conf", "w").write("[request_definition]\nr = sub, obj, act\n[policy_definition]\np = sub, obj, act\n[policy_effect]\n"
                              "e = some(where (p.eft == allow))\n[matchers]\nm = r.sub == p.sub && r.obj == p.obj && r.act == p.act\n")
    open("p.csv", "w").write("\n".join(f"p, {u}, {g}, read" for u, g in pol))
    e = casbin.Enforcer("m.conf", "p.csv"); name = "Casbin"; t = time.perf_counter()
    for u, g in qs_: e.enforce(u, g, "read")
else:
    S = set(pol); name = "in-memory set (Casbin unavailable)"; t = time.perf_counter()
    for u, g in qs_: (u, g) in S
us = (time.perf_counter() - t) / a.n * 1e6
print(f"{name}: {us:.1f} microseconds per decision ({len(pol)} policy rules)")
rep = json.load(open(os.path.join(RESULTS, "reported_results.json")))["revocation_replay"]
if os.path.exists(os.path.join(RESULTS, "revocation_replay.json")):
    rep = json.load(open(os.path.join(RESULTS, "revocation_replay.json")))
print("\nIAM time per query (seconds) = calls per query x measured decision time")
out = {"engine": name, "decision_us": us}
for m in ("LIVE", "TTL 1d", "TTL 7d", "EPOCH-G", "EPOCH-U"):
    out[m] = rep[m]["calls"] * us / 1e6; print(f"  {m:8s} {rep[m]['calls']:5.1f} calls -> {out[m]:.3f} s")
save_json("policy_engine_latency.json", out)
