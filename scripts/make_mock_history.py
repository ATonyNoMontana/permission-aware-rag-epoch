"""Write a synthetic access history with the same schema as the UCI file (for smoke tests only)."""
import sys, os
import numpy as np, pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data/mock_history.csv"
rng = np.random.RandomState(0); n = 60000
t0 = pd.Timestamp("2005-03-25")
req = t0 + pd.to_timedelta(np.sort(rng.randint(0, 3 * 365 * 86400, n)), unit="s")
df = pd.DataFrame(dict(
    ACTION=np.where(rng.rand(n) < 0.55, "add_access", "remove_access"),
    TARGET_NAME=(rng.zipf(1.4, n) % 300) + 9000, LOGIN=rng.randint(40000, 40400, n),
    REQUEST_DATE=req, AUTHORIZATION_DATE=req + pd.to_timedelta(rng.randint(1, 86400, n), unit="s")))
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
df.to_csv(out, index=False)
print("wrote", out, len(df), "rows")
