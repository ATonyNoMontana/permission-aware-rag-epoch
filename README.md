# parag: version-bound authorization caching for permission-aware RAG

Reference implementation and experiments for the manuscript
**"Version-Bound Authorization Decision Caching for Permission-Aware Retrieval-Augmented Generation"**
(working title; see `CITATION.cff`).

Permission-aware RAG systems such as Jeong and Lee (IEEE Access, 2025) ask the identity and access management (IAM)
service about every retrieved document before it reaches the language model. This repository studies two
improvements and measures them on real permission-change data:

1. **Fill-to-k verification.** Candidates are verified in small batches until *k* authorized documents are found,
   instead of dropping denied documents and returning fewer than *k*.
2. **Version-bound decision cache (EPOCH-G / EPOCH-U).** Each cached allow or deny decision carries the policy version of
   its document group (EPOCH-G) or of its user-and-group pair (EPOCH-U). A decision is reused only while the version is
   unchanged. A time-to-live (TTL) cache, the base paper's future-work idea, is included as a baseline.

**Safety property.** An *allow* decision is only taken from a live IAM check or from a cache entry whose version equals
the current one, so a revocation can never be served from the cache (assumption: every permission change bumps the
corresponding version). `tests/test_safety.py` checks this on random revocation streams.

## Main results

Replay of 120 real `remove_access` events from the UCI Amazon Access Samples history (20 most-held resources,
100 queries per day, k = 5; mean with 95% bootstrap CI). Numbers below are the reported ones in
[`results/reported_results.json`](results/reported_results.json); re-running changes them slightly with seeds and hardware.

| Method | Leaked documents per revocation | Revocations with a leak | IAM calls per query |
|---|---|---|---|
| Live verification (LIVE) | 0 | 0% | 40.1 |
| TTL, 1 day | 22.2 [19.2, 25.5] | 85% | 24.6 |
| TTL, 7 days | 285.4 [251.4, 321.1] | 85% | 9.9 |
| TTL, 30 days | 294.5 [259.2, 331.6] | 85% | 8.9 |
| EPOCH-S (system-wide version, ARCADE-style) | 0 | 0% | 30.3 [29.1, 31.5] |
| **EPOCH-G** | **0** | **0%** | 15.5 [14.9, 16.1] |
| **EPOCH-U** | **0** | **0%** | 10.2 [10.1, 10.4] |

Against the system-wide version (EPOCH-S), EPOCH-G needs about 49% and EPOCH-U about 66% fewer IAM calls, both with zero leakage.
EPOCH-U needs about 75% fewer IAM calls than live verification and 59% fewer than a one-day TTL, with zero leakage.
A seven-day TTL is about 0.3 calls per query cheaper than EPOCH-U but leaks 285 documents per revocation on average.


### Offboarding stress test (exp09, 40 users, all rights removed at once)

| Method | Leaked documents | Users with a leak | IAM calls per query |
|---|---|---|---|
| LIVE | 0 | 0% | 33.7 |
| TTL, 1 day | 145.0 [138.5, 151.5] | 100% | 21.1 |
| TTL, 7 days | 1685.0 [1660.0, 1710.4] | 100% | 8.6 |
| EPOCH-S | 0 | 0% | 29.0 |
| EPOCH-G | 0 | 0% | 19.4 |
| EPOCH-U | 0 | 0% | 14.3 |

### Robustness (exp10; middle removal position, 2 seeds; raw output in `results/robustness_summary.txt`)

Mean IAM calls per query; every EPOCH variant leaks 0 documents in every setting, while TTL leaks in 80-95% of revocations.

| Setting | EPOCH-S | EPOCH-G | EPOCH-U | EPOCH-G vs S | EPOCH-U vs S |
|---|---|---|---|---|---|
| 20 groups, k = 5 (2 seeds) | 30.5 | 15.1 | 10.2 | -51% | -67% |
| 20 groups, k = 3 | 28.3 | 14.0 | 9.8 | -51% | -65% |
| 20 groups, k = 10 | 32.0 | 15.6 | 10.6 | -51% | -67% |
| 10 groups, k = 5 | 28.0 | 17.1 | 10.2 | -39% | -64% |
| 50 groups, k = 5 | 33.8 | 15.0 | 10.4 | -56% | -69% |

The fill batch size does not change the call counts, because calls are counted per candidate checked; it only changes the number of
sequential rounds, so no batch-size claim is made. The saved summary covers only the middle removal position and 2 seeds; `exp10_robustness.py` also supports removal positions 0.1 and 0.9 and a third seed (its defaults), but those runs are not part of the reported results.

### Fidelity of the B0 reproduction (exp11, Qwen2.5-3B, 300 questions)

The base paper (Jeong and Lee, Table 5, 1000 questions) reports F1 rising with permission coverage (PermCov): 0.31 at 0%, 0.37 at 41%,
0.45 at 61%, 0.50 at 70% and 0.61 for the admin. Our B0 shows the same monotone trend:

| PermCov | 0% | 51% | 58% | 69% | 100% |
|---|---|---|---|---|---|
| B0 F1 (ours) | 0.000 | 0.208 | 0.227 | 0.244 | 0.318 |

Absolute levels are lower and not comparable: a 3B model, a prompt that forbids answers from outside the context (hence 0.000 with no
documents, while the base paper's LLM answers from its own knowledge), and a different question subset. Only the trend is claimed.

### Missed version bumps (exp08, 60 revocations)

Zero leakage holds only if every permission change bumps its version. When a fraction of changes silently skip the bump,
leakage appears gradually (EPOCH-G: 1.7% of revocations leak at bump probability 0.99, 6.7% at 0.95, 18.3% at 0.75; EPOCH-U
leaks more documents than EPOCH-G in this regime). Even then a one-day TTL leaks in 85% of revocations. See `results/missed_bumps.json`.

![cost versus leakage](figures/fig1_cost_vs_leak.png)

### New: EPOCH-A, a self-healing audit (exp12; results from a full run on the real data)

EPOCH-G's zero-leakage guarantee needs every permission change to bump its version (assumption A1). EPOCH-A keeps EPOCH-G and, with probability
`rho` per cached *allow* hit, re-verifies that decision live; a mismatch proves a missed bump, so the group version is advanced and the whole group is
invalidated. With correct bumps it is as safe as EPOCH-G (tests); with `rho = 0` it is identical to it. Expected stale allows served per missed bump: (1 - rho) / rho.

120 real revocations, mean leaked documents per revocation (`results/audit_selfheal.json`):

| Bump probability | EPOCH-G | EPOCH-A rho=0.05 | rho=0.1 | rho=0.2 | extra calls at rho=0.1 |
|---|---|---|---|---|---|
| 0.95 | 6.86 | 0.57 | 0.39 | 0.17 | +0.4% |
| 0.75 | 24.66 | 2.80 | 1.98 | 0.96 | +0.6% |
| 0.50 | 54.95 | 6.04 | 3.62 | 1.57 | +1.0% |

The audit shrinks the number of leaked documents (by 89-98%) but not the share of revocations with at least one leak, because the first stale allow is served before detection.

### New: 20-seed replication (`results/robustness_seeds20.json`)

At three removal positions, EPOCH-S/G/U leak 0 documents in all runs; EPOCH-G is -49.6 to -50.4% and EPOCH-U -66.3 to -67.5% in calls versus EPOCH-S (SD over seeds 1.4 and 0.6 points).

### New: second dataset, mapping sensitivity, real authorization service

* **SQuAD (800 questions, 658 paragraphs), 120 real revocations** (`results/revocation_replay_squad.json`): EPOCH-S/G/U leak 0; calls per query 12.5 / 3.3 / 1.9; a one-day TTL leaks 66.8 documents per revocation.
* **20 random resource-to-group mappings** (`results/mapping_sensitivity_*.json`): EPOCH-G -51.4% (HotpotQA) and -73.4% (SQuAD), EPOCH-U -66.3% and -84.1% versus EPOCH-S, SD at most 0.9 points; no leak.
* **OpenFGA over HTTP** (`results/openfga_latency.json`): 1.31 ms per check (local server); authorization time per query 52.5 ms (LIVE) vs 13.4 ms (EPOCH-U).

## Repository layout

```
src/parag/        library: corpus, simulators (serve_query, simulate_profiles, replay_history), Amazon history loader
experiments/      one script per experiment (exp01 ... exp14) plus common helpers
tests/            safety invariants and exact-equivalence checks against the first exploratory implementation
results/          reported numbers (reported_results.json) and outputs of fresh runs
figures/          manuscript figures
scripts/          run_all.sh, make_mock_history.py
data/             data instructions (see data/README.md)
```

## Installation

```bash
git clone <this repository>
cd <this repository>
pip install -e .                       # numpy, pandas
pip install -e ".[corpus,plots,dev]"   # to build the HotpotQA corpus, plot, and test
```

## Quick start (no downloads, a few seconds)

```bash
pytest -q                                              # 110 tests
python scripts/make_mock_history.py data/mock_history.csv
python experiments/exp04_revocation_replay.py --synthetic --history data/mock_history.csv --n-rev 5
```

## Reproducing the paper

1. Download the UCI Amazon Access history file into `data/` (see `data/README.md`).
2. `python experiments/exp01_build_corpus.py` builds the cached HotpotQA corpus (800 questions, 7,888 documents, MiniLM
   embeddings, 20 k-means groups, 50 candidates per query).
3. Run the experiments:

| Script | What it produces | Manuscript item |
|---|---|---|
| `exp02_simulated_profiles.py` | Base-paper-style evaluation with simulated permission profiles | Results A |
| `exp03_amazon_sensitivity.py` | Real history replay at 10, 100 and 1000 queries per day | Figure 2 |
| `exp04_revocation_replay.py` | 120 real revocations, cost and leakage with confidence intervals | Figure 1 |
| `exp05_policy_engine_latency.py` | Casbin decision time and time per query | Results D |
| `exp06_make_figures.py` | Figures from fresh outputs (or the reported numbers) | Figures 1 and 2 |
| `exp07_answer_quality.py` | Optional answer F1 (GPU); no meaningful gain, so not claimed | Negative results |
| `exp08_missed_bumps.py` | Fault injection: leakage when some changes fail to bump a version | Discussion, threats to validity |
| `exp09_mass_revocation.py` | Offboarding stress test: one user loses every right at once | Results, stress test |
| `exp10_robustness.py` | Seeds, removal position, k and batch-size sensitivity of the revocation replay | Robustness |
| `exp12_audit_selfheal.py` | EPOCH-A: randomized audit that self-heals when version bumps are missed (new) | Extension |
| `exp13_mapping_sensitivity.py` | 20 different resource-to-group mappings (semi-synthetic pairing), spread of the savings | Robustness |
| `exp14_openfga_latency.py` | Check latency of a real authorization service (OpenFGA over HTTP); needs `openfga run` | Latency |
| `exp11_b0_fidelity.py` | Trend check of B0 answer F1 against permission coverage (base paper Table 5) | Reproduction check |

`scripts/run_all.sh` runs the tests and every experiment in order. The two LLM-based scripts (`exp11`, `exp07`) need a GPU and the `qa` extras, so they run only with `RUN_LLM=1 bash scripts/run_all.sh`; `exp07` is optional and only with `RUN_LLM=2`.

## Related work and positioning

Version-tagged invalidation of authorization caches is established practice outside RAG, and this project does not claim it as new.

| Work | Relation |
| --- | --- |
| Yelisetty, Sural, Nagarakatte. *ARCADE: Retrofitting Databases with ABAC using External Authorization Engines.* arXiv:2610.18660, 2026 | Database authorization cache with TTL and a **system-wide** invalidation timestamp. Implemented here as the baseline `EPOCHS`. |
| Pang et al. *Zanzibar: Google's Consistent, Global Authorization System.* USENIX ATC 2019 | Consistency tokens (zookies) that bound the staleness of ACL checks. |
| Wei, Crampton, Beznosov et al. *Authorization recycling in RBAC systems* (2008) and *in hierarchical RBAC systems* (2011) | Classical reuse of authorization decisions. |
| Shah. *Grounded Cache Routing for RAG.* arXiv:2605.27494, 2026; Zeng and Jin. *FinCacheServe.* arXiv:2607.26076, 2026 | Version-guarded answer caches in RAG; they version document content, not permissions. |
| Jeong and Lee. *Permission-Aware RAG: IAM-Based Access Filtering in Multi-Resource Environments.* IEEE Access, 2025 | Base paper; reproduced as `B0`. |

**What is studied here:** the fine-grained variants (`EPOCHG` per document group, `EPOCHU` per user-and-group pair), fill-to-k retrieval, and an
evaluation on real access-revocation logs (UCI Amazon Access Samples) with leakage-per-revocation and IAM-calls-per-query metrics.
`EPOCHS` is included so that the gain of finer granularity over a global version is measured rather than assumed.

## Limitations

* Permission events are real, but queries come from HotpotQA and the query rate is assumed; no live cloud IAM was used.
* The safety guarantee depends on the version-bump assumption; permissions changed outside the version mechanism
  (for example document-level ACL edits that do not bump a version) are not covered.
* The decision time measured with Casbin depends on policy size and engine; the relative savings follow the call counts.
* The reported figures come from one replay protocol (120 revocations, removal in the middle of an 8-day window).

## License and citation

MIT License (see `LICENSE`). Please cite the accompanying paper; `CITATION.cff` will receive the DOI and the preferred citation after publication.

## Author

Romina Zerafat. If you use this code, please cite it using `CITATION.cff`.
