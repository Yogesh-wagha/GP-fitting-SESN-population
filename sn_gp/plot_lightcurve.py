"""
plot_lc.py  --  display-quality g/r/i light curve of ONE event.

For presentation only: a smooth curve is drawn through the photometry with no
GP and no uncertainty model (the photometry is taken at face value).
Same-night points in a filter are averaged first (Fritz often returns duplicate
measurements per epoch), then a weighted smoothing spline (default) or a
shape-preserving PCHIP interpolant is drawn through the nightly means.

  * left axis  : apparent AB magnitude
  * right axis : absolute magnitude = m - DM   (distance modulus from z;
                 no K-correction, no extinction correction)
  * x axis     : days since the r-band peak of the smooth curve
                 (observed frame by default, --rest divides by 1+z)

    python plot_lc.py --name ZTF21abieuta
    python plot_lc.py --name ZTF21abieuta --rest --xlim -20 80
    python plot_lc.py --name ZTF21abieuta --method pchip
    python plot_lc.py --name ZTF21abieuta --smooth 3 --format png pdf
    python plot_lc.py --name ZTF21abieuta --raw          # show every point, unbinned
    python plot_lc.py --name ZTF21abieuta --z 0.031      # override the BTS redshift
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline, PchipInterpolator
from astropy.cosmology import FlatLambdaCDM

import config

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)          # same cosmology as the analysis
BTS = os.path.expanduser("~/GP_SN/BTS.csv")
OUTDIR = os.path.join(config.FIT_ROOT, "lc_display")

F0_mJy = 3631e3
BAND_COLOR = {"g": "#1b9e2f", "r": "#d62728", "i": "#8c564b"}
BAND_ORDER = {"g": 0, "r": 1, "i": 2}
INST_MARKER = {"ztf": "o", "sdss": "s", "atlas": "D", "ps1": "^", "other": "v"}

NIGHT = 0.3            # days: same-filter points closer than this are averaged
MIN_CURVE_PTS = 4      # fewer nightly epochs -> plot points only, no curve
ERR_FLOOR = 0.02       # mag added in quadrature to spline weights (no over-fitting)
MAX_GAP = 30.0         # days: curve is not drawn across gaps longer than this

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
})


# ------------------------------------------------------------------ data
def _split(f):
    """'ztfg' -> ('ztf', 'g');  'sdssr' -> ('sdss', 'r')."""
    n = str(f).split("::")[-1].lower()
    for p in ("sdss", "ztf", "atlas", "ps1"):
        if n.startswith(p):
            return p, n[len(p):][:1]
    return "other", n[:1]

def load_phot(name, bands=("g", "r", "i"), keep_sdss=False):
    obj = config.load_object(name)
    df = obj["df"].copy()
    if "mag" not in df.columns or "magerr" not in df.columns:
        df = df[df["flux"] > 0].copy()
        df["mag"] = -2.5 * np.log10(df["flux"] / F0_mJy)
        df["magerr"] = (2.5 / np.log(10)) * df["fluxerr"] / df["flux"]
    df = df[np.isfinite(df["mag"]) & np.isfinite(df["magerr"])].copy()
    sp = df["filter"].map(_split)
    df["inst"] = sp.map(lambda p: p[0])
    df["letter"] = sp.map(lambda p: p[1])
    df = df[df["letter"].isin(bands)].copy()
    if not keep_sdss:
        n_sdss = int((df["inst"] == "sdss").sum())
        df = df[df["inst"] != "sdss"].copy()
        if n_sdss:
            print(f"   ignoring {n_sdss} SDSS points (use --keep-sdss to include)")
    if df.empty:
        raise SystemExit(f"{name}: no {'/'.join(bands)} detections")
    return df

def lookup_meta(name):
    if not os.path.exists(BTS):
        return "", np.nan
    bts = pd.read_csv(BTS)
    idc = "ZTFID" if "ZTFID" in bts.columns else bts.columns[0]
    zc = "redshift" if "redshift" in bts.columns else "z"
    row = bts[bts[idc].astype(str) == name]
    if row.empty:
        return "", np.nan
    r = row.iloc[0]
    try:
        z = float(r.get(zc))
        z = z if z > 0 else np.nan
    except (TypeError, ValueError):
        z = np.nan
    return str(r.get("type", "")), z

def distmod(z):
    if not (np.isfinite(z) and z > 0):
        return np.nan
    return float(5.0 * np.log10(cosmo.luminosity_distance(z).to("pc").value / 10.0))


# ------------------------------------------------------------------ smoothing
def bin_nightly(t, m, e, width=NIGHT):
    """Inverse-variance mean of same-filter points closer than `width` days."""
    o = np.argsort(t)
    t, m, e = t[o], m[o], np.maximum(e[o], 1e-3)
    bt, bm, be = [], [], []
    i = 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and t[j + 1] - t[i] < width:
            j += 1
        w = 1.0 / e[i:j + 1] ** 2
        bt.append(np.sum(w * t[i:j + 1]) / w.sum())
        bm.append(np.sum(w * m[i:j + 1]) / w.sum())
        be.append(1.0 / np.sqrt(w.sum()))
        i = j + 1
    return np.array(bt), np.array(bm), np.array(be)

def smooth_curve(t, m, e, method="spline", smooth=1.0, n=800):
    """Smooth curve on a fine grid inside the data span; NaN inside long gaps."""
    if len(t) < MIN_CURVE_PTS:
        return None
    tg = np.linspace(t.min(), t.max(), n)
    if method == "pchip":
        mg = PchipInterpolator(t, m)(tg)                   # passes through every point
    else:
        w = 1.0 / np.sqrt(e ** 2 + ERR_FLOOR ** 2)
        mg = UnivariateSpline(t, m, w=w, k=3, s=smooth * len(t))(tg)
    # don't bridge gaps: blank the curve wherever its bracketing epochs are
    # more than MAX_GAP apart, so it stops exactly at the gap edges
    k = np.clip(np.searchsorted(t, tg), 1, len(t) - 1)
    mg = np.where(t[k] - t[k - 1] <= MAX_GAP, mg, np.nan)
    return tg, mg


def build_bands(df, method, smooth):
    bands = {}
    for f, sub in df.groupby("filter"):
        inst, letter = _split(f)
        t, m, e = bin_nightly(sub["phase"].to_numpy(float),
                              sub["mag"].to_numpy(float),
                              sub["magerr"].to_numpy(float))
        bands[f] = dict(inst=inst, letter=letter, t=t, m=m, e=e,
                        raw=(sub["phase"].to_numpy(float), sub["mag"].to_numpy(float),
                             sub["magerr"].to_numpy(float)),
                        curve=smooth_curve(t, m, e, method, smooth))
    return bands

def find_r_peak(bands):
    """Brightest point of the best-sampled r-band curve; falls back to the
       brightest r point, then to g. Returns (phase, mag, description)."""
    for letter in ("r", "g"):
        cand = [f for f, d in bands.items() if d["letter"] == letter]
        if not cand:
            continue
        with_curve = [f for f in cand if bands[f]["curve"] is not None]
        if with_curve:
            f = max(with_curve, key=lambda f: len(bands[f]["t"]))
            tg, mg = bands[f]["curve"]
            if np.any(np.isfinite(mg)):
                i = int(np.nanargmin(mg))
                tag = "" if letter == "r" else "  (no r curve: using g)"
                return float(tg[i]), float(mg[i]), f"{f} smooth curve{tag}"
        f = max(cand, key=lambda f: len(bands[f]["t"]))
        i = int(np.argmin(bands[f]["m"]))
        return float(bands[f]["t"][i]), float(bands[f]["m"][i]), f"{f} brightest point"
    raise SystemExit("no g or r photometry to define the peak")


# ------------------------------------------------------------------ plot
def plot(name, bands, tpk, mpk, z, sn_type, rest=False, xlim=None,
         show_raw=False, method="spline", formats=("png",), outdir=OUTDIR):
    scale = (1.0 + z) if (rest and np.isfinite(z)) else 1.0
    if rest and not np.isfinite(z):
        print("   warning: no redshift -> plotting observed-frame days")
        rest = False
    to_x = lambda t: (np.asarray(t) - tpk) / scale

    fig, ax = plt.subplots(figsize=(10, 6.5))
    yv = []
    for f in sorted(bands, key=lambda f: (BAND_ORDER.get(bands[f]["letter"], 9), f)):
        d = bands[f]
        col = BAND_COLOR.get(d["letter"], "grey")
        mk = INST_MARKER.get(d["inst"], "v")
        pt, pm, pe = d["raw"] if show_raw else (d["t"], d["m"], d["e"])
        has_curve = d["curve"] is not None
        ax.errorbar(to_x(pt), pm, yerr=pe, fmt=mk, ms=6, color=col, mfc=col,
                    mec="black", mew=0.5, elinewidth=0.9, capsize=2, zorder=3,
                    alpha=0.9, label=f"{f}" if has_curve else f"{f} (points)")
        yv.append(pm)
        if has_curve:
            tg, mg = d["curve"]
            ax.plot(to_x(tg), mg, color=col, lw=2.2, zorder=2)
            yv.append(mg[np.isfinite(mg)])

    v = np.concatenate([a for a in yv if len(a)])
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    pad = 0.08 * ((hi - lo) or 1.0)
    ax.set_ylim(hi + pad, lo - pad)                         # bright at top
    if xlim:
        ax.set_xlim(*xlim)
    ax.axvline(0, color="black", ls=":", lw=1.2, alpha=0.6)

    frame = "rest frame" if rest else "observed frame"
    ax.set_xlabel(f"days since r-band peak ({frame})")
    ax.set_ylabel("apparent magnitude (AB)")
    dm = distmod(z)
    if np.isfinite(dm):
        sec = ax.secondary_yaxis("right", functions=(lambda m, d=dm: m - d,
                                                     lambda M, d=dm: M + d))
        sec.set_ylabel("absolute magnitude (m - DM)")
    else:
        print("   note: no redshift -> no absolute-magnitude axis")

    bits = [name]
    if sn_type:
        bits.append(sn_type)
    if np.isfinite(z):
        bits.append(f"z = {z:.4f}")
    ax.set_title("   |   ".join(bits))
    ax.legend(loc="best", frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    for fmt_ in formats:
        out = os.path.join(outdir, f"{name}_lc.{fmt_}")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"wrote {out}")
    plt.close(fig)
    return dm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=["spline", "pchip"], default="spline",
                    help="spline = smooth (default); pchip = passes through every nightly point")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="spline smoothing multiplier (higher = smoother)")
    ap.add_argument("--rest", action="store_true", help="x axis in rest-frame days")
    ap.add_argument("--xlim", type=float, nargs=2, default=None)
    ap.add_argument("--bands", nargs="+", default=["g", "r", "i"])
    ap.add_argument("--raw", action="store_true",
                    help="plot every individual point instead of nightly means")
    ap.add_argument("--z", type=float, default=None, help="override the BTS redshift")
    ap.add_argument("--keep-sdss", action="store_true",
                    help="include SDSS-filter (SEDM) photometry; ignored by default")
    ap.add_argument("--format", nargs="+", default=["png"])
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args()

    sn_type, z = lookup_meta(a.name)
    if a.z is not None:
        z = a.z
    df = load_phot(a.name, tuple(a.bands), keep_sdss=a.keep_sdss)
    bands = build_bands(df, a.method, a.smooth)
    tpk, mpk, how = find_r_peak(bands)
    dm = plot(a.name, bands, tpk, mpk, z, sn_type, rest=a.rest, xlim=a.xlim,
              show_raw=a.raw, method=a.method, formats=a.format, outdir=a.outdir)

    print(f"\n{a.name}  {sn_type}  z={z:.4f}" if np.isfinite(z) else f"\n{a.name}  z=?")
    print(f"  peak from      : {how}")
    print(f"  peak phase     : {tpk:.2f} d (input phase units)")
    if "mjd" in df.columns:
        ref = float(np.median(df["mjd"] - df["phase"]))
        print(f"  peak MJD       : {tpk + ref:.2f}")
    print(f"  peak app. mag  : {mpk:.3f}")
    if np.isfinite(dm):
        print(f"  peak abs. mag  : {mpk - dm:.3f}   (m - DM, DM = {dm:.3f}; no K-corr.)")
    for f, d in bands.items():
        print(f"  {f:8s} {len(d['raw'][0]):3d} points -> {len(d['t']):3d} nightly epochs"
              f"{'' if d['curve'] is not None else '  (too few for a curve)'}")


if __name__ == "__main__":
    main()