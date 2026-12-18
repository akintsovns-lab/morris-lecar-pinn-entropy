"""Export the paired per-realization localization errors behind Supplementary Table S4 and their
two-sided Wilcoxon signed-rank statistics (same settings as src/benchmark.py: scipy.stats.wilcoxon,
zero_method="wilcox", alternative="two-sided"; a comparison whose differences are all zero is a tie with
p = 1 and no statistic). Reads results/benchmark/realizations.csv and benchmark_summary.json only.

    python3 src/export_paired_errors.py
-> results/benchmark/paired_errors_wilcoxon.csv, results/benchmark/wilcoxon_statistics.json
Added for the Supplementary Materials (post hoc export; does not change any stored result).
"""
import csv, json, os
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
B = os.path.join(ROOT, "results", "benchmark")
M = ["SampEn", "PE", "WPE", "SpEn"]


def main():
    rows = list(csv.DictReader(open(os.path.join(B, "realizations.csv"))))
    C = {}
    for r in rows:
        C.setdefault((r["scenario"], float(r["rho"]), float(r["eta"]), r["variant"]), []).append(r)
    H = json.load(open(os.path.join(B, "benchmark_summary.json")))["hypotheses"]
    pairs, stats = [], []
    for h, key in (("H1", "conditions"), ("H4", "tests")):
        for t in H[h][key]:
            sc, rho, eta, var = t["cond"]
            if h == "H1":
                rs = sorted(C[(sc, rho, eta, var)], key=lambda r: int(r["rep"]))
                x = [float(r["WPE_eps"]) for r in rs]; y = [float(r["PE_eps"]) for r in rs]
                lab = [(r["tag"], "WPE", "PE") for r in rs]
            else:
                P = {int(r["rep"]): r for r in C[(sc, rho, eta, "pinn")]}
                Q = {int(r["rep"]): r for r in C[(sc, rho, eta, "spline")]}
                reps = sorted(set(P) & set(Q))
                x = [float(P[i][f"{m}_eps"]) for i in reps for m in M]
                y = [float(Q[i][f"{m}_eps"]) for i in reps for m in M]
                lab = [(P[i]["tag"] + "|" + Q[i]["tag"], "PINN:" + m, "Cubic spline:" + m) for i in reps for m in M]
            d = np.asarray(x) - np.asarray(y)
            if np.all(d == 0):
                W, p = None, 1.0
            else:
                r = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided"); W, p = float(r.statistic), float(r.pvalue)
            stats.append(dict(hypothesis=h, cond=[sc, rho, eta, var], n_pairs=len(x), W=W, p=p,
                              p_stored=t["p"], p_holm_stored=t["p_holm"]))
            for (tag, a, b), xi, yi in zip(lab, x, y):
                pairs.append(dict(hypothesis=h, condition=f"{sc}|{rho}|{eta}", realization=tag, first=a, second=b,
                                  eps_first=repr(xi), eps_second=repr(yi), difference=repr(xi - yi)))
    with open(os.path.join(B, "paired_errors_wilcoxon.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    json.dump(stats, open(os.path.join(B, "wilcoxon_statistics.json"), "w"), indent=1)
    bad = [s for s in stats if abs(s["p"] - s["p_stored"]) > 1e-12]
    print(f"{len(pairs)} pairs, {len(stats)} tests; p reproduces stored p: {not bad}")


if __name__ == "__main__":
    main()
