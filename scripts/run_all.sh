#!/usr/bin/env bash
# Full pipeline. Run from the repository root. exp01 needs a GPU for speed; the rest run on CPU.
# LLM steps (need GPU + 'qa' extras): RUN_LLM=1 adds exp11 (B0 fidelity); RUN_LLM=2 also adds the optional exp07.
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
python experiments/exp12_audit_selfheal.py
python experiments/exp13_mapping_sensitivity.py
python experiments/exp06_make_figures.py
if [ "${RUN_LLM:-0}" -ge 1 ]; then
  pip install -e ".[qa]" -q
  python experiments/exp11_b0_fidelity.py
fi
if [ "${RUN_LLM:-0}" -ge 2 ]; then
  python experiments/exp07_answer_quality.py
fi
