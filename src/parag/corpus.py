"""Document corpus, candidate rankings and document-to-group assignment."""
from __future__ import annotations
import json
from dataclasses import dataclass
import numpy as np


@dataclass
class Corpus:
    """Everything the permission simulators need, independent of any ML library.

    docs     : document texts (may be empty strings for synthetic corpora)
    questions: list of dicts with keys q, a, sup (supporting titles) when available
    grp      : (n_docs,) group id of each document (target resource in the IAM model)
    rank     : (n_questions, n_candidates) candidate document ids, best first
    gold     : per question, ids of the gold supporting documents
    n_groups : number of groups / resource targets
    """
    docs: list
    questions: list
    grp: np.ndarray
    rank: np.ndarray
    gold: list
    n_groups: int

    @property
    def n_queries(self) -> int:
        return len(self.rank)


def build_hotpotqa_corpus(n_questions: int = 800, n_groups: int = 20, n_candidates: int = 50,
                          seed: int = 1, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                          device: str | None = None) -> Corpus:
    """HotpotQA (distractor, validation) pooled corpus; documents clustered into groups by k-means."""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation").shuffle(seed=seed).select(range(n_questions))
    docs, questions, seen = [], [], {}
    for ex in ds:
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title not in seen:
                seen[title] = len(docs)
                docs.append(title + ": " + " ".join(sents))
        questions.append(dict(q=ex["question"], a=ex["answer"], sup=sorted(set(ex["supporting_facts"]["title"]))))
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer(embed_model, device=device)
    E = emb.encode(docs, normalize_embeddings=True, batch_size=256, show_progress_bar=False).astype("float32")
    grp = KMeans(n_groups, n_init=2, random_state=0).fit_predict(E)
    Q = emb.encode([x["q"] for x in questions], normalize_embeddings=True).astype("float32")
    rank = np.argsort(-(Q @ E.T), axis=1)[:, :n_candidates]
    gold = [[seen[t] for t in x["sup"] if t in seen] for x in questions]
    return Corpus(docs, questions, grp, rank, gold, n_groups)


def build_squad_corpus(n_questions: int = 800, n_groups: int = 20, n_candidates: int = 50, seed: int = 1,
                       embed_model: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None) -> Corpus:
    """Second dataset: SQuAD (validation) paragraphs as documents; gold = the paragraph that contains the answer."""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    ds = load_dataset("rajpurkar/squad", split="validation").shuffle(seed=seed).select(range(n_questions))
    docs, questions, seen, gold = [], [], {}, []
    for ex in ds:
        if ex["context"] not in seen:
            seen[ex["context"]] = len(docs); docs.append(ex["context"])
        questions.append(dict(q=ex["question"], a=ex["answers"]["text"][0], sup=[]))
        gold.append([seen[ex["context"]]])
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer(embed_model, device=device)
    E = emb.encode(docs, normalize_embeddings=True, batch_size=256, show_progress_bar=False).astype("float32")
    grp = KMeans(n_groups, n_init=2, random_state=0).fit_predict(E)
    Q = emb.encode([x["q"] for x in questions], normalize_embeddings=True).astype("float32")
    rank = np.argsort(-(Q @ E.T), axis=1)[:, :n_candidates]
    return Corpus(docs, questions, grp, rank, gold, n_groups)


def synthetic_corpus(n_docs: int = 600, n_questions: int = 200, n_groups: int = 10,
                     n_candidates: int = 30, seed: int = 0) -> Corpus:
    """Small random corpus for tests and smoke runs (no ML dependencies)."""
    rng = np.random.RandomState(seed)
    grp = rng.randint(n_groups, size=n_docs)
    rank = np.stack([rng.permutation(n_docs)[:n_candidates] for _ in range(n_questions)])
    gold = [list(map(int, rng.choice(rank[i], 2, replace=False))) for i in range(n_questions)]
    return Corpus([""] * n_docs, [{} for _ in range(n_questions)], grp, rank, gold, n_groups)


def save_corpus(corpus: Corpus, path: str) -> None:
    np.savez_compressed(path + ".npz", grp=corpus.grp, rank=corpus.rank)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(docs=corpus.docs, questions=corpus.questions, gold=corpus.gold, n_groups=corpus.n_groups), f)


def load_corpus(path: str) -> Corpus:
    z = np.load(path + ".npz")
    with open(path + ".json", encoding="utf-8") as f:
        j = json.load(f)
    return Corpus(j["docs"], j["questions"], z["grp"], z["rank"], j["gold"], j["n_groups"])
