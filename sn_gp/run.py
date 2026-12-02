"""
run.py  --  fit ONE object with ONE (kernel, mean) pair and plot it.

    python3 run.py --name ZTF25aboftol --kernel matern32 --mean_func constant --bands gri

Group 1 (vary kernel, mean=constant): loop kernels yourself:
    for K in se matern32 matern52 rq rq_se changepoint; do
        python3 run.py --name <obj> --kernel $K --mean_func constant; done
Group 2 (vary mean, kernel=matern52):
    for M in constant polynomial bazin villar; do
        python3 run.py --name <obj> --kernel matern52 --mean_func $M; done
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
import gpflow

import config
import kernels
import means
import json
import metrics as metrics_mod
import plotting
from reconstruct import merge_surveys
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # hide TF info/warning/error spam
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # don't even probe for a GPU
warnings.filterwarnings("ignore")     # quiet optimizer chatter for now

GRI_LETTERS = ("g", "r", "i")

def _band_letter(b):
    n = str(b).split("::")[-1]
    for p in ("sdss", "ztf", "atlas", "ps1"):
        if n.startswith(p):
            n = n[len(p):]
    return n[:1].lower() if n else ""
MIN_BAND_POINTS = 5      # bands with fewer surviving points are dropped from the fit

# ---------------------------------------------------------------------------
# FIT WINDOW: every fit uses only a phase window around the reference peak
# (phase 0 from config.load_object), never the entire light curve.
# For each side, the first one available is used:
#   1. --left / --right on the command line (batch_fit.py passes the manual cuts this way)
#   2. lower_cut / upper_cut from manual_cuts.csv
#   3. the default window for the event's type (below)
# ---------------------------------------------------------------------------
CUTS_CSV = os.path.expanduser("~/GP_SN/review_site/manual_cuts.csv")   # same files batch_fit.py reads
BTS_CSV  = os.path.expanduser("~/GP_SN/BTS_SESN.csv")
DEFAULT_WINDOW = {"SLSN-I": (200.0, 600.0)}    # (days before peak, days after peak)
DEFAULT_WINDOW_OTHER = (100.0, 500.0)            # all other types


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def resolve_window(name, left=None, right=None):
    """Return (left, right, source_left, source_right) for this event."""
    man_l = man_r = None
    if os.path.exists(CUTS_CSV):
        c = pd.read_csv(CUTS_CSV, dtype=str).fillna("")
        row = c[c["ZTFID"] == name]
        if not row.empty:
            man_l = _num(row.iloc[0].get("lower_cut"))
            man_r = _num(row.iloc[0].get("upper_cut"))
    sn_type = ""
    if os.path.exists(BTS_CSV):
        b = pd.read_csv(BTS_CSV)
        col = "ZTFID" if "ZTFID" in b.columns else b.columns[0]
        hit = b[b[col].astype(str) == name]
        if not hit.empty:
            sn_type = str(hit.iloc[0].get("type", ""))
    dl, dr = DEFAULT_WINDOW.get(sn_type, DEFAULT_WINDOW_OTHER)

    def pick(cli, man, default):
        if cli is not None:
            return cli, "command line"
        if man is not None:
            return man, "manual cut"
        return default, f"default for {sn_type or 'unknown type'}"

    left, src_l = pick(left, man_l, dl)
    right, src_r = pick(right, man_r, dr)
    return left, right, src_l, src_r


def fit_object(name, kernel_name, mean_name, bands_mode="gri", left=None, right=None,
               gap_l=None, gap_r=None, cp_days=None, merge=False):
    obj = config.load_object(name)
    if merge:
        obj = merge_surveys(obj)
    t = obj["t"]
    mask = np.ones(len(t), dtype=bool)
    if left  is not None: mask &= (t >= -left)
    if right is not None: mask &= (t <=  right)

    # ---- band selection: THIS NOW AFFECTS THE FIT, not just the plot ----
    if bands_mode == "gri":
        letters = np.array([_band_letter(f) for f in obj["df"]["filter"]])
        mask &= np.isin(letters, list(GRI_LETTERS))

    # ---- drop sparse bands (counted AFTER the phase/band cuts) ----
    filt = obj["df"]["filter"].to_numpy()
    counts = {}
    for f in filt[mask]:
        counts[f] = counts.get(f, 0) + 1
    sparse = [f for f, c in counts.items() if c < MIN_BAND_POINTS]
    if sparse:
        print(f"  dropping sparse bands (<{MIN_BAND_POINTS} pts): "
              + ", ".join(f"{f}({counts[f]})" for f in sorted(sparse)))
        mask &= ~np.isin(filt, sparse)

    for key in ("t", "w", "y", "yerr"):
        obj[key] = obj[key][mask]
    obj["df"] = obj["df"].iloc[mask].reset_index(drop=True)
    if len(obj["df"]) == 0:
        raise SystemExit(f"{name}: no photometry left after cuts + bands={bands_mode}")
    obj["bands"] = sorted(obj["df"]["filter"].unique(),
                          key=lambda f: config.WAVE_EFF_UM[f])
    obj["n_bands"] = len(obj["bands"])

    # ---- standardize the two input axes (store transforms to map back) ----

    tstd = config.Standardizer(obj["t"])
    wstd = config.Standardizer(obj["w"])
    Xt = tstd.forward(obj["t"])
    Xw = wstd.forward(obj["w"])
    X = np.column_stack([Xt, Xw]).astype(np.float64)
    Y = obj["y"].reshape(-1, 1).astype(np.float64)


    cp_locs_std = None          # for changepoint kernels
    gibbs_peak_std = 0.0        # default Gibbs anchor = phase 0 (peak)
    if cp_days is not None:
        d1, d2 = cp_days
        if d1 is not None:
            cp_locs_std = [float(tstd.forward(np.array([d1]))[0])]
            gibbs_peak_std = float(tstd.forward(np.array([d1]))[0])   # re-anchor Gibbs to the real peak
        if d2 is not None:
            cp_locs_std.append(float(tstd.forward(np.array([d2]))[0]))

    # standardized wavelength of each band (blue->red), for the mean functions
    band_waves_std = wstd.forward([config.WAVE_EFF_UM[b] for b in obj["bands"]])

    # ---- lambda policy: free if enough bands, else fixed ----
    free_lambda = obj["n_bands"] >= config.N_BANDS_FREE_LAMBDA
    # kernel = kernels.build_kernel(kernel_name, free_lambda)

    kernel = kernels.build_kernel(kernel_name, free_lambda, cp_locs=cp_locs_std)

    # bound changepoint locations so they can't wander off-data
    if kernel_name in ("changepoint", "changepoint_1"):
        cp = kernel.kernels[0].base
        kernels.bound_cp_locations(
            cp,
            lo=float(tstd.forward(np.array([-10.0]))[0]),
            hi=float(tstd.forward(np.array([ 10.0]))[0]),
        )
    # re-anchor Gibbs dip to the (possibly overridden) peak
    if kernel_name == "gibbs":
        gk = kernel.kernels[0].base                 # _TimeOnly wraps GibbsTime
        gk.t_peak.assign(gibbs_peak_std)
    
    # set the wavelength length scale (standardized units); fix it if sparse
    k_wave = kernel.kernels[1]
    k_wave.lengthscales.assign(config.LAMBDA_SCALE_FIXED / wstd.sd)
    if not free_lambda:
        gpflow.set_trainable(k_wave.lengthscales, False)

    mean = means.build_mean(mean_name, obj["n_bands"], band_waves_std)

    # ---- model: per-point measurement errors enter as a fixed noise diagonal;
    #      gpflow's likelihood variance acts as extra (tiny) jitter ----
    model = gpflow.models.GPR(
        data=(X, Y), kernel=kernel, mean_function=mean,
        noise_variance=float(np.median(obj["yerr"] ** 2)),
    )
    # bake per-point variances in by scaling: GPR uses a scalar noise, so we
    # approximate heteroscedastic errors by adding them to the kernel diagonal
    # via a custom likelihood is overkill here; instead we keep the scalar noise
    # and rely on the 3% floor. (For strict per-point errors, switch to a
    # heteroscedastic likelihood later.)

    gpflow.optimizers.Scipy().minimize(
        model.training_loss, model.trainable_variables,
        options=dict(maxiter=500),
    )

    m = metrics_mod.compute_aic_bic(model, n=len(obj["y"]))

# write a machine-readable sidecar so the batch driver can collect metrics
    def _params(mdl):
        return {path: np.array(p).tolist()
                for path, p in gpflow.utilities.parameter_dict(mdl).items()}
    
    tag = "" if bands_mode == "gri" else "_all"
    os.makedirs(config.JSON_DIR, exist_ok=True)
    record = dict(
        name=name, kernel=kernel_name, mean=mean_name,
        bands_mode=bands_mode, merge_surveys=bool(merge),
        left=left, right=right, gap_l=gap_l, gap_r=gap_r,
        cp_days=list(cp_days) if cp_days else None,
        t_mean=float(tstd.mu), t_sd=float(tstd.sd),
        w_mean=float(wstd.mu), w_sd=float(wstd.sd),
        free_lambda=bool(free_lambda),
        bands=list(obj["bands"]),
        k=m["k"], lnL=m["lnL"], n=m["n"], AIC=m["AIC"], BIC=m["BIC"],
        params=_params(model),
    )
    with open(os.path.join(config.JSON_DIR,
              f"{name}_{kernel_name}_{mean_name}{tag}.json"), "w") as f:
        json.dump(record, f, indent=2)

    print(f"\n{name}  kernel={kernel_name}  mean={mean_name}  "
          f"(free_lambda={free_lambda})")
    print(f"  k={m['k']}  lnL={m['lnL']:.2f}  AIC={m['AIC']:.2f}  BIC={m['BIC']:.2f}")
    gpflow.utilities.print_summary(model)

    # ---- prediction slice for one band (returns DATA units) ----
    def predict_slice(band, wave_um):
        tg = np.linspace(obj["t"].min() - 5, obj["t"].max() + 5, 300)
        Xs = np.column_stack([tstd.forward(tg),
                              np.full_like(tg, wstd.forward(wave_um))])
        mu, var = model.predict_f(Xs)
        return tg, mu.numpy().ravel(), np.sqrt(var.numpy().ravel())

    t0_phase = None
    if hasattr(model.mean_function, "t0"):
        t0_std = float(np.ravel(model.mean_function.t0.numpy())[0])
        t0_phase = tstd.inverse(t0_std)        # standardized time -> phase [days]

    outdir = config.FIG_DIR if bands_mode == "gri" else os.path.join(config.FIG_DIR, "allbands")
    os.makedirs(outdir, exist_ok=True)
    plotting.plot_fit(obj, predict_slice, m, kernel_name, mean_name,
                      gri=(bands_mode == "gri"), t0_phase=t0_phase, outdir=outdir)
    return model, m



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="ZTF id, e.g. ZTF25acemaph")
    ap.add_argument("--kernel", required=True,
        choices=["se", "matern32", "matern52", "rq", "rq_se", "changepoint", "gibbs", "changepoint_1"])
    ap.add_argument("--mean_func", required=True,
                    choices=["constant", "polynomial", "bazin", "villar"])
    ap.add_argument("--bands", choices=["gri", "all"], default="gri",
                help="which filters go INTO the fit (default gri)")
    ap.add_argument("--left",  type=float, default=None,
                help="keep phase >= peak - left (accepts negatives)")
    ap.add_argument("--right", type=float, default=None,
                    help="keep phase <= peak + right (accepts negatives)")  
    ap.add_argument("--outdir", default="figs",
                    help="subfolder under sn_gp/ for the PNG + JSON (default figs)") 
    ap.add_argument("--gap_l", type=float, default=None,
                    help="left edge (phase, days) of an interior region to EXCLUDE from the fit")
    ap.add_argument("--gap_r", type=float, default=None,
                    help="right edge (phase, days) of the excluded region")  
    ap.add_argument("--merge-surveys", action="store_true",
        help="treat sdssg/sdssr/sdssi as the same filters as ztfg/ztfr/ztfi "
             "(default: separate). Output goes to json_merged/ and fig_merged/")
    ap.add_argument("--cp_loc", default=None,
        help="changepoint location(s) in PHASE DAYS, comma-separated "
             "(e.g. '3' or '-1,6'). Overrides kernel default; also re-anchors Gibbs.")
    
    args = ap.parse_args()
    # merged fits live in *_merged folders, and anything written to a *_merged
    # folder must be a merged fit: config pointing there switches merging on
    merge = args.merge_surveys or config.JSON_DIR.rstrip("/").endswith("_merged")
    if merge:
        if not config.JSON_DIR.rstrip("/").endswith("_merged"):
            config.JSON_DIR += "_merged"
        if not config.FIG_DIR.rstrip("/").endswith("_merged"):
            config.FIG_DIR += "_merged"
    print(f"  output: {config.JSON_DIR}  (merge_surveys={merge})")
    cp_days = None
    if args.cp_loc:
        parts = [float(x) for x in args.cp_loc.split(",")]
        cp_days = (parts[0], parts[1] if len(parts) > 1 else None)
    left, right, src_l, src_r = resolve_window(args.name, args.left, args.right)
    print(f"  fit window: phase {-left:+.1f} to {right:+.1f} d   "
          f"(left: {src_l}, right: {src_r})")
    if not (-left < 0 < right):
        print("  WARNING: this window does not contain the peak (phase 0) -- check the cut values")
    fit_object(args.name, args.kernel, args.mean_func, bands_mode=args.bands,
            left=left, right=right,
            gap_l=args.gap_l, gap_r=args.gap_r, cp_days=cp_days,
            merge=merge)


if __name__ == "__main__":
    main()