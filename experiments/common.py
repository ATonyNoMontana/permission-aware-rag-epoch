"""Shared helpers for the experiment scripts."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from parag import load_corpus, synthetic_corpus, build_hotpotqa_corpus, build_squad_corpus, save_corpus, AccessHistory

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--corpus", default="data/hotpot_800", help="path prefix of a saved corpus (see exp01)")
    p.add_argument("--synthetic", action="store_true", help="use a small random corpus (smoke test)")
    p.add_argument("--history", default="data/amzn-anon-access-samples-history-2.0.csv", help="UCI access history CSV")
    p.add_argument("--k", type=int, default=5); p.add_argument("--batch", type=int, default=5)
    return p


def get_corpus(args):
    if args.synthetic:
        return synthetic_corpus(n_docs=1500, n_questions=400, n_groups=20, n_candidates=50, seed=0)
    if not os.path.exists(args.corpus + ".npz"):
        sys.exit(f"corpus not found at {args.corpus}; run experiments/exp01_build_corpus.py first")
    return load_corpus(args.corpus)


def save_json(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print("saved", os.path.join("results", name))
