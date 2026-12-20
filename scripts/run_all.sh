#!/usr/bin/env bash
# Full pipeline. Run from the repository root. exp01 needs a GPU for speed; the rest run on CPU.
set -euo pipefail
pip install -e . -q
pytest -q
python experiments/exp01_build_corpus.py
python experiments/exp02_simulated_profiles.py
python experiments/exp03_amazon_sensitivity.py
python experiments/exp04_revocation_replay.py
python experiments/exp05_policy_engine_latency.py
python experiments/exp08_missed_bumps.py
python experiments/exp09_mass_revocation.py
python experiments/exp10_robustness.py
python experiments/exp06_make_figures.py
