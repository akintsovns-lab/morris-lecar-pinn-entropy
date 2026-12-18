# Figure S1 inputs: re-run of four Scenario B realizations

Figure S1 was drawn from a re-run of the four Scenario B PINN realizations rep00 (rho = 0.50, 0.20, 0.10, 0.05;
eta = 0) with the stored configurations (`configs/`) and the same seeds (initialization seed 9000 + rep; mask
seed rule of `src/train.py`). The original trajectory archives of these runs were not available. This was the
only training done for the supplementary package; it was done for Figure S1 only.

Nothing else was changed: `results/pinn/*.json`, `results/metrics/`, `results/entropy/`, `results/benchmark/`,
and Tables S1-S4 are those of the original runs. The checksums in `results/large_files_sha256.txt` refer to the
original archives, not to the files in this folder.

## Contents

* `pinn/B_rho*_eta0.00_rep00_pinn.npz` and `.json`: outputs of the re-run, written by
  `python3 src/train.py --scenario B --rho <rho> --eta 0.0 --rep 0 --variant pinn` (2 threads, `configs/pinn.yaml`).
* `reference/ref_I<current>.npz`: reference trajectories at the five test currents, taken from release v1.0.1 of
  this code (`morris-lecar-pinn-entropy-v1.0.1.zip`). The re-run itself used the v1.0.1 reference archives of all
  34 PINN currents, because training needs them; only the five used by Figure S1 are included. Their SHA-256
  checksums differ from those listed for the original archives, but Vmax, Vmin, period and spike count of all 34
  agree with `results/reference_summary.json` to within a relative 5e-10.
* `rerun_comparison.json` and `rerun_comparison.txt`: comparison of the re-run with the stored results
  (run metadata and training history, reconstruction metrics as computed by `src/evaluate.py`, and entropies as
  computed by `src/stage5_entropy_rec.py`).

## Result of the comparison

The re-run is not bit-identical to the original runs (different archive checksums). The scaling constants Vc and
Vs agree to within a relative 2e-11, and the training loss already differs by about 1e-5 (relative) at the first
logged iteration. Spike counts and quiescent flags are the same at all 34 currents. Largest relative differences
per realization:

| Realization | relL2_V | rmse_V | SampEn | PE | WPE | SpEn |
|---|---|---|---|---|---|---|
| `B_rho0.50_eta0.00_rep00_pinn` | 0.028 | 0.028 | 0.0038 | 0.037 | 0.00027 | 0.00015 |
| `B_rho0.20_eta0.00_rep00_pinn` | 0.016 | 0.016 | 0.0037 | 0.086 | 0.00036 | 0.00018 |
| `B_rho0.10_eta0.00_rep00_pinn` | 0.013 | 0.013 | 0.0027 | 0 | 0.00029 | 8.8e-05 |
| `B_rho0.05_eta0.00_rep00_pinn` | 0.23 | 0.23 | 0.024 | 0.0051 | 0.022 | 0.0015 |

Large relative differences of near-zero quantities (for example `amp_err`, `period_relerr`) are listed in
`rerun_comparison.json`; the headline lines at the end of `rerun_comparison.txt` give the median relL2_V of each
realization (stored and re-run).
