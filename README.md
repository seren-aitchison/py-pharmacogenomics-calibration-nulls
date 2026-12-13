
# Pharmacogenomics Probability Calibration & Permutation Nulls in Python

Reproducible Python benchmark evaluating out-of-fold probability calibration (`Brier score`) against label-permutation null distributions under fold-isolated feature scaling.

```bash
python3 scripts/run_all.py

```


## Data & caveats

* **Data: simulated.** The input is generated inside `scripts/` with a fixed random seed (42), so every run reproduces the same numbers. No real samples, patients or compounds are used.
* Simulated data is used on purpose: the structure of the data is known, so you can check whether the method recovers it. The outputs are demonstrations of a method, not biological findings.
* This is a **supporting** repository: a compact, single-language version of a method. Its evidence level is listed in the [evidence ledger](https://github.com/seren-aitchison/seren-aitchison/blob/main/EVIDENCE.md). Flagship repositories add claim tests and CI under the [repository standard](https://github.com/seren-aitchison/seren-aitchison/blob/main/STANDARDS.md).

## Licence

Code is released under the [MIT Licence](LICENSE). To cite this repository, use [`CITATION.cff`](CITATION.cff).
