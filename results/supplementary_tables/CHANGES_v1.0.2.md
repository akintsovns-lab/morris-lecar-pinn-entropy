# Changes in v1.0.2 of the Supplementary Materials

Consistency fixes only. No model was retrained, no experiment was re-run, and no stored numerical
result was edited. Seeds, statistical methods, alpha and decision rules are unchanged. Tables are
written by the generators (`src/supplementary.py`, and the LaTeX table builder of the PDF); none was
edited by hand. Unchanged: 341 realizations, 105 PINN realizations, 95 stored PINN training histories.

## 1. Code-availability URL/DOI (repository variant of the PDF)

* GitHub URL (verified: Zenodo record of v1.0.1, field related identifiers, and the repository's tags v1.0.0 and
  v1.0.1): `[URL]` -> https://github.com/akintsovns-lab/morris-lecar-pinn-entropy
* Zenodo DOI of this version: does not exist yet; `[DOI]` left as it is. The DOI of the previous release v1.0.1
  (https://doi.org/10.5281/zenodo.25075770) is not the DOI of v1.0.2 and was not used for it.
  The repository variant of the PDF is NOT READY FOR SUBMISSION until the authors supply the DOI.
* The ZIP variant contains no placeholder.

## 2. Table S3: footnote d and the ODE-LSQ relative L2 errors

Facts: `results/metrics/` holds 10 ODE-LSQ metrics files (B, rho = 0.05, eta = 0: rep00-rep04;
C, rho = 0.05, eta = 0.1: rep00-rep04). The relative L2 medians of these two conditions are the
nanmedians over those 5 files (`src/stage6_benchmark.py`, `benchmark_summary.json`); recomputing them
from the 5 files reproduces the stored values exactly. The values are therefore kept; the number of
realizations behind them is now stated.

| Row | Column | Old | New |
|---|---|---|---|
| B, 0.05, 0.0, ODE-LSQ | Rel. L2 V / w | 3.9e-8 / 1.35e-7 | 3.9e-8 (e) / 1.35e-7 (e) |
| C, 0.05, 0.1, ODE-LSQ | Rel. L2 V / w | 0.00128 / 0.0112 | 0.00128 (e) / 0.0112 (e) |

* Footnote d: the count "10 of the 100 ODE-LSQ realizations" is now generated from the files, not typed.
* New footnote e: "median over the realizations whose reconstruction metrics are stored in
  results/metrics/, not over all n: B, rho = 0.05, eta = 0: n_L2 = 5 (rep00-rep04); C, rho = 0.05,
  eta = 0.1: n_L2 = 5 (rep00-rep04); n in these rows refers to the entropy statistics".
* `results/supplementary_tables/Table_S3_conditions.md`: the same note is appended under the table
  (all rows unchanged).

## 3. Table S4: W = 0 with p = 1

Facts: in H1 "B, 0.5, 0.0" 9 of 10 paired differences are zero and one is non-zero (-0.1); in
H1 "C, 0.2, 0.05" likewise one is non-zero. With zero differences discarded (zero_method='wilcox') a
single non-zero difference gives W = 0 and two-sided p = 1, so the stored values are correct. All
other W = 0 rows have 2-3 non-zero differences of one sign (W = 0 valid). p and pHolm recomputed
from `results/benchmark/paired_errors_wilcoxon.csv` match `benchmark_summary.json` in every row.
H1 and H4 verdicts stay INCONCLUSIVE.

| Row | Column | Old | New |
|---|---|---|---|
| H1, WPE vs PE, B, 0.5, 0.0 | W | 0 | 0 (f) |
| H1, WPE vs PE, C, 0.2, 0.05 | W | 0 | 0 (f) |

* New footnote f: "a single non-zero difference gives W = 0 and two-sided p = 1 (zero differences
  discarded, zero_method='wilcox')". Footnote e (all differences zero) is unchanged.

## 4. Machine-specific paths in the run logs

* 8 run logs in `results/log/` contained the repository root of the machine that ran the study
  (174 occurrences, each followed by a repository path). That prefix was removed, giving
  repository-relative paths; no other content was modified. List, counts and SHA-256 of the original
  and of the shipped copy: `results/log/SANITIZED_LOGS.md`. The originals are kept privately.
* The logs are now included (v1.0.1 package: excluded).
* PDF and README sentence: "Machine-specific paths in the run logs were replaced by
  repository-relative paths; no other content was modified."
* New unit test `tests/test_no_absolute_paths.py` fails if any shipped text file contains an
  absolute path. Unit tests: 21 -> 22 passed.
* `STATE.json` and `results/large_files_sha256.txt` are unchanged (neither lists the logs).

## Other

* `DIRECTORY_TREE.txt` listed its own size as 0 B (the file was truncated before the tree was
  computed); it now lists its real size. Totals: see `DIRECTORY_TREE.txt`.

## 5. Reproducibility documentation

`results/entropy/reference_entropy.json` (input of stage 6 and of `src/figures.py`) is not in this package, in
release v1.0.1 or in any other available file. It is computed by `src/stage5_entropy_ref.py` from the 292 reference
trajectories `results/reference/ref_I*.npz`, which are not included; the copies in release v1.0.1 do not match the
SHA-256 checksums of the original archives in `results/large_files_sha256.txt` (0 of 292), so the file was not
recomputed. No file was added.

* README and both PDFs: `python3 run_all.py --quick` was described as working from the stored results. It is now
  marked as not supported by this package as distributed, with the reasons (README section "Reproducibility from
  this package"). The command and its description in `run_all.py` are unchanged.
* README: Figures 1-8 and the numbers of the article were marked as reproducible from the stored results; they are
  now marked as needing in part archives that are not included.
* README and PDFs now list the commands verified from this package alone: unit tests, `src/supplementary.py`,
  `src/export_paired_errors.py`, `src/supplementary_figures.py`.

## 6. Version

* Package version 1.0.1 -> 1.0.2 (`CITATION.cff`, README). Version 1.0.2 is not used by any earlier release (GitHub
  tags: v1.0.0, v1.0.1; Zenodo versions: v1.0.0, v1.0.1). It has not been released; no release date and no DOI are
  given. References to v1.0.1 as the origin of the code and of the Figure S1 reference archives are unchanged.
* `CITATION.cff`: `repository-code` added; comment on the DOI updated.
