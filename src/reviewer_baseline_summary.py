"""Reproduce the SD and spike-count baseline table from saved reconstructions."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from benchmark import IC, auc_sep, detect_derivative
from grids import pinn_currents

OUT = os.path.join(ROOT, "results", "benchmark", "reviewer_baseline_summary.json")
CONDS = [
    ("B", 0.05, 0.00),
    ("C", 0.05, 0.01),
    ("C", 0.05, 0.05),
    ("C", 0.05, 0.10),
    ("C", 0.20, 0.10),
]
METHODS = ("pinn", "dataonly", "spline", "odelsq")


def _baseline_curves(tag, method, currents):
    if method == "odelsq":
        path = os.path.join(ROOT, "results", "pinn", tag + ".npz")
        with np.load(path) as data:
            Is = np.asarray(data["I"], dtype=float)
            V = np.asarray(data["V"], dtype=float)
        sd = []
        spike_count = []
        for current in currents:
            y = V[int(np.argmin(np.abs(Is - current)))]
            sd.append(float(np.std(y)))
            spike_count.append(int(np.sum((y[:-1] < -10.0) & (y[1:] >= -10.0))))
        return np.asarray(sd), np.asarray(spike_count)

    entropy_path = os.path.join(ROOT, "results", "entropy", "rec", tag + ".json")
    metrics_path = os.path.join(ROOT, "results", "metrics", tag + ".json")
    if not os.path.isfile(entropy_path) or not os.path.isfile(metrics_path):
        return None
    with open(entropy_path, encoding="utf-8") as handle:
        entropy = json.load(handle)
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)
    try:
        sd = [entropy[f"{current:.4f}"]["sd"] for current in currents]
        spike_count = [metrics[f"{current:.4f}"]["n_spikes_hat"] for current in currents]
    except (KeyError, TypeError):
        return None
    return np.asarray(sd, dtype=float), np.asarray(spike_count, dtype=float)


def _summarize(curves, currents):
    sd, spike_count = curves
    return {
        "variance_eps_median": float(
            np.median([abs(detect_derivative(currents, row)[0] - IC) for row in sd])
        ),
        "variance_auc_median": float(np.median([auc_sep(currents, row) for row in sd])),
        "spike_count_eps_median": float(
            np.median([abs(detect_derivative(currents, row)[0] - IC) for row in spike_count])
        ),
        "spike_count_auc_median": float(
            np.median([auc_sep(currents, row) for row in spike_count])
        ),
    }


def main():
    currents = np.asarray(pinn_currents(), dtype=float)
    rows = []
    for scenario, rho, eta in CONDS:
        for method in METHODS:
            pattern = os.path.join(
                ROOT,
                "results",
                "pinn",
                f"{scenario}_rho{rho:.2f}_eta{eta:.2f}_rep*_{method}.json",
            )
            tags = sorted(os.path.basename(path)[:-5] for path in glob.glob(pattern))
            if method == "odelsq":
                tags = sorted(
                    os.path.basename(path)[:-4]
                    for path in glob.glob(
                        os.path.join(
                            ROOT,
                            "results",
                            "pinn",
                            f"{scenario}_rho{rho:.2f}_eta{eta:.2f}_rep*_odelsq.npz",
                        )
                    )
                )
            realization_results = []
            for tag in tags:
                curves = _baseline_curves(tag, method, currents)
                if curves is not None:
                    realization_results.append(curves)
            if not realization_results:
                continue
            aggregated = tuple(
                np.stack([result[index] for result in realization_results])
                for index in range(2)
            )
            rows.append(
                {
                    "scenario": scenario,
                    "rho": rho,
                    "eta": eta,
                    "method": method,
                    "n": len(realization_results),
                    **_summarize(aggregated, currents),
                }
            )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(OUT)
    print(f"rows={len(rows)}; masks_per_row={sorted({row['n'] for row in rows})}")


if __name__ == "__main__":
    main()
