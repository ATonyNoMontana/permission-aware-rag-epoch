"""Figures for the manuscript. Uses fresh run outputs in results/ when present, otherwise the reported numbers."""
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rep = json.load(open(os.path.join(RESULTS, "reported_results.json")))
def pick(name, key):
    f = os.path.join(RESULTS, name)
    return json.load(open(f)) if os.path.exists(f) else rep[key]
rev = pick("revocation_replay.json", "revocation_replay")
sens = pick("sensitivity_query_rate.json", "sensitivity_query_rate")
# sensitivity JSON written by exp03 holds dicts per method; reported one holds plain numbers
sens = {r: {m: (v["calls"] if isinstance(v, dict) else v) for m, v in d.items()} for r, d in sens.items()}

C = {"LIVE": "#444444", "TTL 1d": "#d95f02", "TTL 7d": "#e6ab02", "TTL 30d": "#a6761d", "EPOCH-S": "#1f78b4", "EPOCH-G": "#1b9e77", "EPOCH-U": "#7570b3"}
OFF = {"TTL 30d": (-7, -16), "TTL 7d": (9, 6)}; HA = {"TTL 30d": "right"}
os.makedirs("figures", exist_ok=True)

fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
for k in C:
    d = rev[k]; x, y = d["calls"], d["leaks"]; lo, hi = d["calls_ci"]
    ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="s" if "EPOCH" in k else "o", color=C[k], ms=8, capsize=3)
    ax.annotate(k, (x, y), textcoords="offset points", xytext=OFF.get(k, (7, 8)), fontsize=9, color=C[k], ha=HA.get(k, "left"))
ax.set_yscale("symlog", linthresh=10); ax.set_ylim(-1, 600)
ax.set_xlabel("IAM calls per query (lower is cheaper)"); ax.set_ylabel("Leaked documents per real revocation\n(symlog scale)")
ax.set_title(f"Cost vs. leakage on {rev.get('n_revocations', 120)} real Amazon revocations", fontsize=11)
ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig1_cost_vs_leak.png")

q = sorted(int(r) for r in sens)
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
for k in [m for m in C if m in sens[str(q[0])]]:
    ax.plot(q, [sens[str(r)][k] for r in q], marker="s" if "EPOCH" in k else "o", color=C[k],
            lw=2.4 if "EPOCH" in k else 1.6, ls="-" if "EPOCH" in k or k == "LIVE" else "--", label=k)
ax.set_xscale("log"); ax.set_xticks(q); ax.set_xticklabels(q)
ax.set_xlabel("Queries per day"); ax.set_ylabel("IAM calls per query")
ax.set_title("Sensitivity to query rate (no revocation; all leaks = 0)", fontsize=11)
ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), columnspacing=1.0, handlelength=1.6)
ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/fig2_query_rate.png")
print("saved figures/fig1_cost_vs_leak.png, figures/fig2_query_rate.png")
