# Changelog

## 0.2.0
- Added `EPOCHS`, a system-wide-version baseline modelled on ARCADE (arXiv:2610.18660).
- Cache entries now carry a global version; safety tests cover `EPOCHS`.
- README: related work and positioning.

## 0.1.0
- Initial release: B0, LIVE, TTL, EPOCH-G, EPOCH-U, nine experiments, equivalence and safety tests.
- Added exp10_robustness (seeds, removal position, k, batch size).
- Real Amazon results for exp04, exp08, exp09 added; EPOCH-S in fig1 and README.
- Added robustness results (k, groups, 2 seeds).
- Added exp11 (B0 fidelity trend) and compatibility fix for newer transformers in qa.py.
