"""Build and cache the HotpotQA corpus (800 questions, MiniLM embeddings, k-means groups). Needs GPU or patience."""
from common import *

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/hotpot_800"); p.add_argument("--n-questions", type=int, default=800)
p.add_argument("--groups", type=int, default=20); p.add_argument("--candidates", type=int, default=50)
p.add_argument("--dataset", choices=["hotpotqa", "squad"], default="hotpotqa")
a = p.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
c = (build_squad_corpus if a.dataset == "squad" else build_hotpotqa_corpus)(a.n_questions, a.groups, a.candidates)
save_corpus(c, a.out)
print("docs", len(c.docs), "queries", c.n_queries, "saved to", a.out)
