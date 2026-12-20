"""Optional: does filling k authorized documents improve answer F1 over the base paper's drop-denied rule?

Expected outcome (our runs): no meaningful F1 difference with Qwen2.5-3B/7B, so the manuscript does not claim one.
Requires a GPU and the 'qa' extras.
"""
from common import *
from parag.qa import load_llm, generate, f1
from parag.simulate import make_profile

p = base_parser(__doc__); p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct"); p.add_argument("--four-bit", action="store_true")
p.add_argument("--n", type=int, default=300)
a = p.parse_args(); c = get_corpus(a); tok, lm = load_llm(a.model, a.four_bit)
out = {}
for cov in (0.25, 0.5, 0.75):
    aG, flip = make_profile(c, cov, 100); auth = aG[c.grp] ^ flip
    memo, res, ans = {}, {"B0": [], "FILL": []}, {"B0": [], "FILL": []}
    for qi in range(min(a.n, c.n_queries)):
        cand = [int(d) for d in c.rank[qi]]
        final = {"B0": [d for d in cand[:a.k] if auth[d]], "FILL": [d for d in cand if auth[d]][:a.k]}
        for m, ids in final.items():
            key = (qi, tuple(ids))
            if key not in memo:
                memo[key] = generate(tok, lm, c.questions[qi]["q"], [c.docs[d] for d in ids]) if ids else "INSUFFICIENT"
            res[m].append(f1(memo[key], c.questions[qi]["a"])); ans[m].append(0 if "INSUFFICIENT" in memo[key].upper() else 1)
    out[str(cov)] = {m: dict(f1=float(np.mean(res[m])), answered=float(np.mean(ans[m]))) for m in res}
    print("coverage", cov, {m: f"F1={v['f1']:.3f} answered={v['answered']:.2f}" for m, v in out[str(cov)].items()})
save_json("answer_quality.json", out)
