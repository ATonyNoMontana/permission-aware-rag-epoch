# Data

Nothing in this folder is committed except this note.

* **HotpotQA** is downloaded automatically by `experiments/exp01_build_corpus.py` (`hotpotqa/hotpot_qa`, distractor setting).
* **UCI Amazon Access Samples** (real `add_access` / `remove_access` history) must be downloaded once from the UCI Machine
  Learning Repository ("Amazon Access Samples") and the file `amzn-anon-access-samples-history-2.0.csv` placed here.
  Only this history file is needed (columns `ACTION`, `TARGET_NAME`, `LOGIN`, `AUTHORIZATION_DATE`); the very large
  main samples file is not used.
* `python scripts/make_mock_history.py data/mock_history.csv` writes a synthetic file with the same schema for smoke tests.
