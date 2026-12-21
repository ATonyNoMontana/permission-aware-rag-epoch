"""Decision latency of a real, separate authorization service (OpenFGA, Zanzibar-style) over HTTP, instead of in-process Casbin.
Starts nothing itself: run `openfga run` first (the Colab notebook does this). Converts IAM calls per query into time per query."""
from common import *
import time, urllib.request

p = argparse.ArgumentParser(); p.add_argument("--url", default="http://localhost:8080"); p.add_argument("--users", type=int, default=300)
p.add_argument("--groups", type=int, default=20); p.add_argument("--n", type=int, default=2000)
a = p.parse_args()

def call(path, body=None):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req) as r: return json.loads(r.read() or b"{}")

store = call("/stores", {"name": "parag"})["id"]
model = call(f"/stores/{store}/authorization-models", {"schema_version": "1.1", "type_definitions": [
    {"type": "user"},
    {"type": "group", "relations": {"viewer": {"this": {}}},
     "metadata": {"relations": {"viewer": {"directly_related_user_types": [{"type": "user"}]}}}}]})["authorization_model_id"]
rng = np.random.RandomState(0); tuples = [{"user": f"user:u{u}", "relation": "viewer", "object": f"group:g{g}"}
                                         for u in range(a.users) for g in range(a.groups) if rng.rand() < 0.5]
for i in range(0, len(tuples), 100):
    call(f"/stores/{store}/write", {"writes": {"tuple_keys": tuples[i:i + 100]}, "authorization_model_id": model})
qs = [(rng.randint(a.users), rng.randint(a.groups)) for _ in range(a.n)]
for u, g in qs[:50]: call(f"/stores/{store}/check", {"tuple_key": {"user": f"user:u{u}", "relation": "viewer", "object": f"group:g{g}"}, "authorization_model_id": model})
lat = []
for u, g in qs:
    t = time.perf_counter()
    call(f"/stores/{store}/check", {"tuple_key": {"user": f"user:u{u}", "relation": "viewer", "object": f"group:g{g}"}, "authorization_model_id": model})
    lat.append((time.perf_counter() - t) * 1e3)
lat = np.array(lat); ms = float(lat.mean())
print(f"OpenFGA check over HTTP: mean {ms:.2f} ms, p50 {np.percentile(lat,50):.2f}, p95 {np.percentile(lat,95):.2f}, p99 {np.percentile(lat,99):.2f} ({len(tuples)} tuples)")
rep = json.load(open(os.path.join(RESULTS, "revocation_replay.json")))
out = {"engine": "OpenFGA (HTTP, local)", "decision_ms_mean": ms, "p95_ms": float(np.percentile(lat, 95)), "tuples": len(tuples)}
for m in ("LIVE", "TTL 1d", "TTL 7d", "EPOCH-S", "EPOCH-G", "EPOCH-U"):
    out[m] = rep[m]["calls"] * ms / 1e3; print(f"  {m:8s} {rep[m]['calls']:5.1f} calls -> {out[m]:.3f} s per query")
save_json("openfga_latency.json", out)
