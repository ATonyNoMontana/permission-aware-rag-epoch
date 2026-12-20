"""B0 fidelity: does answer F1 of the base-paper rule (drop denied top-k) rise with permission coverage, as in Jeong and Lee Table 5?"""
from common import *
from parag.qa import load_llm, generate, f1
from parag.simulate import make_profile

p = base_parser(__doc__); p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct"); p.add_argument("--n", type=int, default=300)
a = p.parse_args(); c = get_corpus(a); tok, lm = load_llm(a.model)
out = {}
for cov in (0.0, 0.3, 0.5, 0.7, 1.0):
    if 0 < cov < 1:
        aG, flip = make_profile(c, cov, 100)
    else:
        aG, flip = np.full(c.n_groups, cov == 1.0), np.zeros(len(c.grp), bool)
    auth = aG[c.grp] ^ flip
    permcov = float(auth.mean()); s = []
    for qi in range(min(a.n, c.n_queries)):
        ids = [int(d) for d in c.rank[qi][:a.k] if auth[int(d)]]
        ans = generate(tok, lm, c.questions[qi]["q"], [c.docs[d] for d in ids]) if ids else "INSUFFICIENT"
        s.append(f1(ans, c.questions[qi]["a"]))
    out[str(cov)] = dict(permcov=permcov, f1=float(np.mean(s)))
    print(f"target {cov}  actual PermCov {permcov:.2%}  B0 F1 {np.mean(s):.3f}", flush=True)
save_json("b0_fidelity.json", out)
