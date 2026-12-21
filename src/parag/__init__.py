"""parag: version-bound authorization decision caching for permission-aware RAG."""
from .simulate import METHODS, serve_query, simulate_profiles, replay_history
from .corpus import Corpus, build_hotpotqa_corpus, build_squad_corpus, synthetic_corpus, save_corpus, load_corpus
from .amazon import AccessHistory
from .stats import bootstrap_ci

__all__ = [
    "METHODS", "serve_query", "simulate_profiles", "replay_history",
    "Corpus", "build_hotpotqa_corpus", "build_squad_corpus", "synthetic_corpus", "save_corpus", "load_corpus",
    "AccessHistory", "bootstrap_ci",
]
__version__ = "0.1.0"
