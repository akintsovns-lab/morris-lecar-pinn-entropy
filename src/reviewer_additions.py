"""Reviewer-requested exploratory baselines and observation-only threshold sensitivity."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from benchmark import detect_derivative, auc_sep, IC
from entropy import all_entropies, MEASURES
from grids import pinn_currents
from sparse import cfg as scfg
from train import observations

OUT = os.path.join(ROOT, "results", "benchmark")
CONDS = [("B", 0.05, 0.0), ("C", 0.05, 0.01), ("C", 0.05, 0.05),
         ("C", 0.05, 0.10), ("C", 0.20, 0.10)]


def median_mad(x):
    x = np.asarray(x, float)
    return float(np.median(np.abs(x - np.median(x))) / 0.67448975)


def crossings(t, V, thr=-10.0):
    V = np.asarray(V)
    t = np.asarray(t)
    return int(np.sum((V[:-1] < thr) & (V[1:] >= thr)))


def run_baselines(sc, rho, eta, variant):
    pattern = os.path.join(ROOT, "results", "pinn",
                           f"{sc}_rho{rho:.2f}_eta{eta:.2f}_rep*_{variant}.npz")
    fs = sorted(glob.glob(pattern))
    fs = [f for f in fs if os.path.exists(f[:-4] + ".json")]
    if not fs:
        return None
    P = pinn_currents()
    sd_eps, spike_eps = [], []
    mad_eps = {k: [] for k in (1.0, 2.0, 3.0)}
    res_eps = {k: [] for k in (1.0, 2.0, 3.0)}
    mad_auc = {k: [] for k in (1.0, 2.0, 3.0)}
    res_auc = {k: [] for k in (1.0, 2.0, 3.0)}
    for fn in fs:
        d = np.load(fn)
        Is = np.asarray(d["I"], float)
        V = np.asarray(d["V"], float)
        t = np.asarray(d["t"], float)
        sd_curve, spike_curve = [], []
        mad_curves = {k: {m: [] for m in MEASURES} for k in mad_eps}
        res_curves = {k: {m: [] for m in MEASURES} for k in res_eps}
        for j, I in enumerate(P):
            q = int(np.argmin(np.abs(Is - I)))
            y = V[q]
            sd_curve.append(float(np.std(y)))
            spike_curve.append(crossings(t, y))
            tag = os.path.basename(fn)[:-4]
            rep = int(tag.split("_rep")[1].split("_")[0])
            o = observations(I, j, rho, eta, rep)
            mad_noise = median_mad(np.diff(o["V_obs"]))
            residual = o["V_obs"] - y[np.floor(o["t_obs"] / 0.1).astype(int)]
            res_noise = median_mad(residual)
            for k in mad_eps:
                mad_floor = k * mad_noise
                res_floor = k * res_noise
                for m in MEASURES:
                    mad_curves[k][m].append(all_entropies(y[::10], dict(sd_floor=mad_floor))[m])
                    res_curves[k][m].append(all_entropies(y[::10], dict(sd_floor=res_floor))[m])
        P = np.asarray(P, float)
        sd_eps.append(abs(detect_derivative(P, np.asarray(sd_curve))[0] - IC))
        spike_eps.append(abs(detect_derivative(P, np.asarray(spike_curve))[0] - IC))
        for k in mad_eps:
            for m in MEASURES:
                h = np.asarray(mad_curves[k][m])
                mad_eps[k].append(abs(detect_derivative(P, h)[0] - IC))
                mad_auc[k].append(auc_sep(P, h))
                h = np.asarray(res_curves[k][m])
                res_eps[k].append(abs(detect_derivative(P, h)[0] - IC))
                res_auc[k].append(auc_sep(P, h))
    out = {
        "n": len(fs),
        "variance_baseline_eps_median": float(np.median(sd_eps)),
        "spike_count_baseline_eps_median": float(np.median(spike_eps)),
        "observation_mad_threshold": {
            str(k): {
                "eps_median_over_realizations_and_measures": float(np.median(mad_eps[k]) if mad_eps[k] else np.nan),
                "auc_median": float(np.median(mad_auc[k]) if mad_auc[k] else np.nan),
            } for k in mad_eps
        },
        "reconstruction_residual_threshold": {
            str(k): {
                "eps_median_over_realizations_and_measures": float(np.median(res_eps[k]) if res_eps[k] else np.nan),
                "auc_median": float(np.median(res_auc[k]) if res_auc[k] else np.nan),
            } for k in res_eps
        },
        "note": "exploratory; k was not selected on training currents"
    }
    return out


def main():
    out = {}
    for sc, rho, eta in CONDS:
        key = f"{sc}|{rho}|{eta}"
        out[key] = {}
        for variant in ("pinn", "spline", "odelsq", "dataonly"):
            r = run_baselines(sc, rho, eta, variant)
            if r:
                out[key][variant] = r
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "reviewer_additions.json")
    json.dump(out, open(fn, "w"), indent=2)
    print(fn)


if __name__ == "__main__":
    main()
