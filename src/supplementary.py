"""Supplementary Tables S1-S4 generated from results/ only -> supplementary/ (Markdown).

Figures S1-S3 are drawn only by src/supplementary_figures.py -> figures/supplementary/.
"""
import os, sys, json, glob, ast
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "supplementary"); os.makedirs(OUT, exist_ok=True)
M = ["SampEn", "PE", "WPE", "SpEn"]
COL = dict(SampEn="#1b6ca8", PE="#d1495b", WPE="#edae49", SpEn="#00798c")
VCOL = dict(pinn="#1b6ca8", spline="#d1495b", odelsq="#00798c", dataonly="#edae49", noadapt="#6a4c93")
S = yaml.safe_load(open(os.path.join(ROOT, "configs", "sparse.yaml")))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def g(x, n=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{n}g}"


def table_s1(B):
    c = B["SNIC_criteria"]; f = B["folds"][0]; ff = B["fit_free"]
    ev = {
        "simple_zero_eigenvalue": f"eigenvalues at the fold: {f['eig'][0]:.1e}, {f['eig'][1]:.4f} ms^-1",
        "nondegenerate_fold": f"d2I/dV*2 = {f['d2I_dV2']:.4f}",
        "transversal": f"dF/dI = {f['dF_dI']:.3g}",
        "stable_cycle_above": "all nontrivial Floquet multipliers < 1 above I_SN (Poincare shooting)",
        "orbit_approaches_SN": "minimum distance of the cycle to (V_SN, w_SN) decreases as I -> I_SN+",
        "period_diverges": f"free fit beta = {ff['beta']:.5f} +/- {ff['err']['beta']:.1e}",
        "no_cycle_below": "no sustained oscillation below I_SN in direct simulation from multiple initial conditions",
        "Ic_consistent": f"|I_c(fit) - I_SN| = {abs(ff['Ic'] - B['I_SN']):.1e} uA/cm^2",
    }
    L = ["# Table S1. SNIC verification criteria", "", "| Criterion | Satisfied | Evidence |", "|---|---|---|"]
    for k, v in c.items():
        L.append(f"| {k.replace('_', ' ')} | {'yes' if v else 'no'} | {ev.get(k, '')} |")
    L += ["", f"SNIC confirmed: {B['SNIC_confirmed']}. Values from results/bifurcation.json."]
    open(os.path.join(OUT, "Table_S1_SNIC_criteria.md"), "w").write("\n".join(L) + "\n")


def table_s2():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RES, "pinn", "*.json"))):
        d = json.load(open(fn))
        rows.append((d.get("tag", os.path.basename(fn)[:-5]), d.get("seed", ""), d.get("wall_s", "")))
    L = ["# Table S2. Seeds and realization indices", "",
         f"Mask seed = {S['mask_seed_base']} + rep; noise seed = {S['noise_seed_base']} + rep; "
         f"network initialization seed = {S['init_seed_base']} + rep (Scenario A: {S['init_seed_base']} + init). "
         "Parametric experiment: masks 77000 + 100 * seed + j (j = current index). "
         "All realizations that were run are listed; none was discarded.", "",
         "| Realization | Init seed | Wall time (s) |", "|---|---|---|"]
    for t, s, w in rows:
        try:
            w = f"{float(w):.0f}"
        except (TypeError, ValueError):
            w = ""
        L.append(f"| {t} | {s} | {w} |")
    open(os.path.join(OUT, "Table_S2_seeds.md"), "w").write("\n".join(L) + "\n")


def table_s3(BS):
    L = ["# Table S3. Per-condition summary statistics", "",
         "Median localization error eps_k (uA/cm^2) with bootstrap 95% CI of the median, median AUC, "
         "median relative L2 errors of V and w on test currents, n = number of realizations.", "",
         "| Scenario | rho | eta | Method | n | " + " | ".join(f"eps {k} [CI]" for k in M) +
         " | " + " | ".join(f"AUC {k}" for k in M) + " | relL2 V | relL2 w |",
         "|" + "---|" * (5 + 2 * len(M) + 2)]
    for key, a in sorted(BS["conditions"].items(), key=lambda kv: (kv[1]["scenario"], -kv[1]["rho"], kv[1]["eta"], kv[1]["variant"])):
        e = " | ".join(f"{g(a[k+'_eps_median'])} [{g(a[k+'_eps_ci'][0])}, {g(a[k+'_eps_ci'][1])}]" for k in M)
        u = " | ".join(g(a[k + "_auc_median"], 3) for k in M)
        L.append(f"| {a['scenario']} | {a['rho']} | {a['eta']} | {a['variant']} | {a['n']} | {e} | {u} | "
                 f"{g(a.get('relL2_V_med_test'), 3)} | {g(a.get('relL2_w_med_test'), 3)} |")
    # relL2 medians: over the realizations whose metrics are stored in results/metrics/ (may be fewer than n)
    mf = {}
    for f in sorted(glob.glob(os.path.join(RES, "metrics", "*.json"))):
        t = os.path.basename(f)[:-5].split("_")
        mf.setdefault((t[0], float(t[1][3:]), float(t[2][3:]), t[4]), []).append("_".join([t[3]] + t[5:]))
    notes = []
    for key, a in sorted(BS["conditions"].items()):
        k = (a["scenario"], float(a["rho"]), float(a["eta"]), a["variant"])
        v = a.get("relL2_V_med_test")
        if v is not None and v == v and len(mf.get(k, [])) != a["n"]:
            notes.append(f"{a['scenario']} {a['rho']} {a['eta']} {a['variant']}: n_L2 = {len(mf[k])} ({', '.join(mf[k])})")
    n_ode = sum(1 for k, v in mf.items() if k[3] == "odelsq" for _ in v)
    n_ode_all = sum(a["n"] for a in BS["conditions"].values() if a["variant"] == "odelsq")
    L += ["", f"relL2 V and relL2 w are medians over the realizations whose metrics are stored in results/metrics/ "
          f"(ODE-LSQ: {n_ode} of {n_ode_all} realizations); where this number n_L2 is smaller than n, "
          "n refers to the entropy statistics: " + "; ".join(notes) + "."]
    open(os.path.join(OUT, "Table_S3_conditions.md"), "w").write("\n".join(L) + "\n")


def table_s4(BS):
    H = BS["hypotheses"]
    L = ["# Table S4. Paired tests (two-sided Wilcoxon signed-rank, Holm correction within each hypothesis)", ""]
    for h, d in H.items():
        L += [f"## {h}: verdict {d.get('verdict', 'n/a')}", ""]
        rows = d.get("conditions") or d.get("tests") or []
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            keys = [k for k in rows[0].keys()]
            L += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
            for r in rows:
                L.append("| " + " | ".join(g(r[k]) if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")
        else:
            L.append("```\n" + json.dumps({k: v for k, v in d.items() if k != "verdict"}, indent=1, default=str)[:4000] + "\n```")
        L.append("")
    open(os.path.join(OUT, "Table_S4_tests.md"), "w").write("\n".join(L) + "\n")



if __name__ == "__main__":
    B = json.load(open(os.path.join(RES, "bifurcation.json")))
    BS = json.load(open(os.path.join(RES, "benchmark", "benchmark_summary.json")))
    table_s1(B); table_s2(); table_s3(BS); table_s4(BS)
    print("supplementary written:", sorted(os.listdir(OUT)))
