"""Supplementary Figures S1-S3 of the article, drawn from stored results only -> figures/supplementary/

    python3 src/supplementary_figures.py

Writes figures/supplementary/Figure_S1.pdf, Figure_S2.pdf, Figure_S3.pdf (vector) and Figure_S1.png,
Figure_S2.png, Figure_S3.png (600 dpi copies). This script is the only code that draws Figures S1-S3.
No title is printed inside the images; method names are those of the manuscript. Output is
byte-reproducible for a given software environment (no time stamps are written).

Inputs (all stored results; nothing is trained or recomputed):
  Figure S1  results/figure_s1_rerun/pinn/B_rho{0.50,0.20,0.10,0.05}_eta0.00_rep00_pinn.npz (PINN voltage) and
             results/figure_s1_rerun/reference/ref_I<current>.npz for the five test currents (reference voltage);
             the four PINN archives come from a re-run of these realizations with the stored configurations
             and the same seeds (results/figure_s1_rerun/README.md); the stored results/pinn/*.json,
             metrics and tables are those of the original runs and were not changed;
             test currents from configs/sparse.yaml via src/sparse.py (current_split).
  Figure S2  results/entropy/rec/<Realization ID>.json (median over realizations), reference entropies and
             I_crit from results/benchmark/benchmark_summary.json.
  Figure S3  results/pinn/<Realization ID>.json (field history), realization list from
             results/benchmark/realizations.csv, iteration counts from configs/pinn.yaml.
If an input of Figure S1 is missing, the script stops with the list of missing files.
"""
import glob
import json
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results"); S1DIR = os.path.join(RES, "figure_s1_rerun"); OUT = os.path.join(ROOT, "figures", "supplementary")
M = ["SampEn", "PE", "WPE", "SpEn"]
METHOD = {"pinn": "PINN", "spline": "Cubic spline", "odelsq": "ODE-LSQ", "dataonly": "Data-only network",
          "noadapt": "PINN-fw"}
# Okabe-Ito colours (colour-blind safe), distinguished further by line style
OKABE = {"reference": "#000000", "pinn": "#0072B2", "spline": "#D55E00", "odelsq": "#009E73",
         "dataonly": "#56B4E9", "noadapt": "#CC79A7"}
LS = {"reference": "-", "pinn": "-", "spline": "--", "odelsq": "-.", "dataonly": ":", "noadapt": (0, (5, 1, 1, 1))}
UA = r"$\mu$A cm$^{-2}$"
PNG_DPI = 600
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans", "svg.hashsalt": "supplementary", "path.simplify": True})


def save(fig, name):
    """Vector PDF + 600 dpi PNG, without time stamps (byte-reproducible)."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=PNG_DPI, metadata={"Software": None})
    plt.close(fig)
    print("written:", os.path.relpath(os.path.join(OUT, name + ".pdf"), ROOT), "and .png")


def fig_s1():
    """Reference (black) and PINN (blue) voltage at the five test currents; Scenario B, eta = 0, rep 00 of each rho."""
    from sparse import current_split
    S = yaml.safe_load(open(os.path.join(ROOT, "configs", "sparse.yaml")))
    test = [float(x) for x in current_split()["test"]]
    tags = [f"B_rho{r:.2f}_eta0.00_rep00_pinn" for r in S["rho_levels"]]
    need = [os.path.join(S1DIR, "pinn", t + ".npz") for t in tags] + \
           [os.path.join(S1DIR, "reference", f"ref_I{I:08.4f}.npz") for I in test]
    missing = [os.path.relpath(p, ROOT) for p in need if not os.path.exists(p)]
    if missing:
        sys.exit("Figure S1 not drawn; missing input files:\n  " + "\n  ".join(missing))
    fig, axs = plt.subplots(len(tags), len(test), figsize=(7.1, 1.2 * len(tags) + 0.75), sharex=True,
                            squeeze=False, constrained_layout=True)
    for i, t in enumerate(tags):
        z = np.load(os.path.join(S1DIR, "pinn", t + ".npz"))
        for j, I in enumerate(test):
            ax = axs[i, j]; k = int(np.argmin(np.abs(z["I"] - I)))
            if abs(float(z["I"][k]) - I) > 1e-9:
                sys.exit(f"Figure S1: current {I} not found in {t}.npz")
            r = np.load(os.path.join(S1DIR, "reference", f"ref_I{I:08.4f}.npz"))
            ax.plot(r["t_dense"], r["V_dense"], color=OKABE["reference"], lw=0.7, label="Reference")
            ax.plot(z["t"], z["V"][k], color=OKABE["pinn"], lw=0.6, ls=(0, (4, 1.5)), label="PINN")
            if i == 0:
                ax.set_title(f"$I$ = {I:.2f} {UA}")
            if j == 0:
                ax.set_ylabel(f"$\\rho$ = {float(t.split('_')[1][3:]):g}\n$V$ (mV)")
    # vertical tick labels without axis offset; one number format per column (all rows alike)
    for j in range(len(test)):
        dec = 0
        for ax in axs[:, j]:
            tk = ax.get_yticks()
            step = float(np.min(np.diff(tk)))
            dec = max(dec, next(d for d in range(10) if abs(step * 10 ** d - round(step * 10 ** d)) < 1e-6))
        for ax in axs[:, j]:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, d=dec: f"{0.0 if abs(v) < 0.5 * 10 ** -d else v:.{d}f}".replace("-", "\N{MINUS SIGN}")))
    for ax in axs[-1]:
        ax.set_xlabel("$t$ (ms)")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "Figure_S1")


def fig_s2():
    """Median entropy over realizations vs current, all methods; Scenario B rho 0.05 and Scenario C rho 0.05 eta 0.1."""
    BS = json.load(open(os.path.join(RES, "benchmark", "benchmark_summary.json")))
    I = np.array(BS["reference"]["I_34"]); Hr = BS["reference"]["H_ref_34"]; Ic = BS["extra"]["I_crit"]
    conds = [("B", 0.05, 0.0), ("C", 0.05, 0.1)]
    fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.6), constrained_layout=True)
    for i, (sc, rho, eta) in enumerate(conds):
        for j, k in enumerate(M):
            ax = axs[i, j]
            ax.plot(I, Hr[k], color=OKABE["reference"], lw=1.3, ls="-", label="Reference", zorder=5)
            for v in ("pinn", "spline", "odelsq", "dataonly", "noadapt"):
                fs = sorted(glob.glob(os.path.join(RES, "entropy", "rec", f"{sc}_rho{rho:.2f}_eta{eta:.2f}_rep*_{v}.json")))
                if not fs:
                    continue
                Hs = np.array([[json.load(open(f))[f"{x:.4f}"][k] for x in I] for f in fs])
                ax.plot(I, np.median(Hs, 0), color=OKABE[v], lw=0.9, ls=LS[v], label=METHOD[v])
                print(f"Figure S2: {sc} rho={rho} eta={eta} {k} {METHOD[v]}: n = {len(fs)}")
            ax.axvline(Ic, color="0.5", lw=0.6, ls=(0, (2, 2)))
            ax.set_xlim(39.4, 41.2)
            ax.set_title(f"{k}\n{sc}: $\\rho$ = {rho:g}, $\\eta$ = {eta:g}")
            if i == 1:
                ax.set_xlabel(f"$I$ ({UA})")
            if j == 0:
                ax.set_ylabel("Entropy (dimensionless)")
    seen = {}
    for ax in axs[:, 0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen.keys()), loc="outside lower center", ncol=6, frameon=False)
    save(fig, "Figure_S2")


def fig_s3():
    """Total loss vs cumulative training iteration for every stored PINN training history, one panel per condition."""
    import csv
    pc = yaml.safe_load(open(os.path.join(ROOT, "configs", "pinn.yaml")))
    off = {"wfit": pc["n_warmup"], "adam": pc["n_warmup"] + pc["n_wfit"],
           "lbfgs": pc["n_warmup"] + pc["n_wfit"] + pc["n_adam"]}
    real = list(csv.DictReader(open(os.path.join(RES, "benchmark", "realizations.csv"))))
    expected = {}
    for r in real:
        if r["variant"] == "pinn":
            expected.setdefault((r["scenario"], float(r["rho"]), float(r["eta"])), []).append(r["tag"])
    conds = sorted(expected, key=lambda c: ({"A": 0, "B": 1, "C": 2}[c[0]], -c[1], c[2]))
    fig, axs = plt.subplots(3, 4, figsize=(7.1, 5.6), sharex=True, constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    cols = [cmap(x) for x in np.linspace(0, 0.92, 10)]
    MK = ["o", "s", "^", "v", "D", "<", ">", "p", "*", "h"]
    n_plot, missing = 0, []
    for ax, c in zip(axs.flat, conds):
        have = 0
        for tag in sorted(expected[c]):
            fn = os.path.join(RES, "pinn", tag + ".json")
            if not os.path.exists(fn):
                missing.append(tag); continue
            d = json.load(open(fn)); h = d["history"]
            idx = d["init"] if c[0] == "A" else d["rep"]
            x = np.array([off[e["stage"]] + e["it"] for e in h], float)
            ax.semilogy(x, [e["loss"] for e in h], color=cols[idx], lw=0.7, marker=MK[idx], ms=2.4, mfc="none", mew=0.6)
            have += 1; n_plot += 1
        ax.set_title(f"{c[0]}: $\\rho$ = {c[1]:g}, $\\eta$ = {c[2]:g}\n{have} of {len(expected[c])} stored")
        ax.grid(True, which="major", lw=0.3, color="0.85")
    for ax in axs[-1]:
        ax.set_xlabel("Training iteration")
    for ax in axs[:, 0]:
        ax.set_ylabel("Total loss")
    lg = axs.flat[len(conds)]
    lg.axis("off")
    hs = [plt.Line2D([], [], color=cols[i], lw=0.8, marker=MK[i], ms=3.5, mfc="none", mew=0.7) for i in range(10)]
    lg.legend(hs, [f"rep {i:02d} (Scenario A: init {i})" if i < 5 else f"rep {i:02d}" for i in range(10)],
              loc="center", frameon=False, title="Realization index")
    for ax in axs.flat[len(conds) + 1:]:
        ax.axis("off")
    save(fig, "Figure_S3")
    print(f"Figure S3: {n_plot} of {sum(len(v) for v in expected.values())} PINN training histories plotted; "
          f"not stored: {', '.join(missing) if missing else 'none'}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:]  # optional: S1 S2 S3
    for name, f in (("S1", fig_s1), ("S2", fig_s2), ("S3", fig_s3)):
        if not only or name in only:
            f()
