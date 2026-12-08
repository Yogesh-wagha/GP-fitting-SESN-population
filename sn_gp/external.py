"""
external.py  --  fit and measure ONE supernova from another survey with the
same pipeline as the BTS population, so it can be compared with it
(plot_sne.py --compare NAME).

    python external.py --name SN2024agi --csv 2024agi.csv --type "SN Ic" --z 0.0225
    python external.py --name SN2024agi --csv 2024agi.csv --type "SN Ic" --z 0.0225 \\
                       --av 0.08 --left 30 --right 150
    python external.py --name SN2024agi --kernel gibbs --skip-fit     # change the kernel only

INPUT CSV: one row per detection, AB magnitudes. Column names are matched
case-insensitively, any of:
    time   : mjd | jd                 (JD is converted to MJD)
    mag    : mag | magnitude
    error  : magerr | mag_err | e_mag | emag | dmag | err | mag_error
    filter : filter | band | flt | filt | passband
    upper limits (optional): upperlimit | upper_limit | is_upper | limit | uplim
        -> rows flagged 1/true are dropped; rows without an error are dropped too.
Only g, r, i are fitted (as for the population). Recognised names: g r i,
g' r' i', gp rp ip, sdssg, ps1g / ps1::g, ztfg / ztf_g / zg, ... Anything else is
ignored and listed. Non-ZTF g/r/i are treated as SDSS-like, and since the
population fits merge SDSS into ZTF, they all end up as the g / r / i bands.

WHAT IT DOES (same code and rules as the population)
  1. photometry  -> fit/external/csv/NAME.csv
  2. GP fit, all 4 kernels, SDSS/ZTF merged, phase window = --left/--right or
     the default window for --type (run.py)  -> fit/external/json, fit/external/fig
  3. kernel = lowest BIC, or --kernel        -> fit/external/events.csv
  4. measure_population.py --external NAME   -> fit/external/external_measurements.csv
Look at the four PNGs in fit/external/fig: if the lowest-BIC kernel is not the
best-looking fit, rerun with  --kernel K --skip-fit.
"""

import os
import re
import sys
import json
import argparse
import subprocess
import numpy as np
import pandas as pd

import config

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = ["gibbs", "changepoint", "changepoint_1", "matern32"]

COLUMNS = dict(
    time=["mjd", "jd"],
    mag=["mag", "magnitude"],
    err=["magerr", "mag_err", "e_mag", "emag", "dmag", "err", "mag_error", "e_magnitude"],
    filter=["filter", "band", "flt", "filt", "passband"],
    upper=["upperlimit", "upper_limit", "is_upper", "limit", "uplim", "upper"],
)

# lower-case input filter name -> pipeline filter name
FILTER_ALIAS = {}
for _b in "gri":
    for _a in (_b, f"{_b}'", f"{_b}p", f"sdss{_b}", f"sdss_{_b}", f"sdss-{_b}", f"sdss::{_b}",
               f"ps1{_b}", f"ps1_{_b}", f"ps1-{_b}", f"ps1::{_b}", f"{_b}_sloan", f"sloan{_b}"):
        FILTER_ALIAS[_a] = f"sdss{_b}"
    for _a in (f"ztf{_b}", f"ztf_{_b}", f"ztf-{_b}", f"ztf::{_b}", f"p48{_b}", f"z{_b}"):
        FILTER_ALIAS[_a] = f"ztf{_b}"


def canonical_type(t):
    """Spell --type as the population does ('Ibn', 'sn ibn' -> 'SN Ibn'), so the
       event is matched to its class in the comparison plots."""
    t = " ".join(str(t).split())
    pop = os.path.join(config.FIT_ROOT, "population_measurements.csv")
    if not t or not os.path.exists(pop):
        return t
    known = pd.read_csv(pop, usecols=["type"])["type"].dropna().astype(str).unique()
    for k in known:
        kl = k.lower()
        if t.lower() in (kl, kl[3:] if kl.startswith("sn ") else kl):
            return k
    print(f"WARNING: type '{t}' is not in the population ({', '.join(sorted(known))});"
          " it is fitted and plotted, but has no class to be compared within")
    return t


# ---------------------------------------------------------------- 1. photometry
def _find(df, names, what, required=True):
    low = {str(c).strip().lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    if required:
        raise SystemExit(f"no {what} column; expected one of {names}, got {list(df.columns)}")
    return None


def prepare(name, src):
    raw = pd.read_csv(src, sep=None, engine="python", comment="#")
    tcol = _find(raw, COLUMNS["time"], "time (mjd / jd)")
    mcol = _find(raw, COLUMNS["mag"], "magnitude")
    ecol = _find(raw, COLUMNS["err"], "magnitude-error")
    fcol = _find(raw, COLUMNS["filter"], "filter")
    ucol = _find(raw, COLUMNS["upper"], "upper-limit", required=False)

    d = pd.DataFrame(dict(
        mjd=pd.to_numeric(raw[tcol], errors="coerce"),
        mag=pd.to_numeric(raw[mcol], errors="coerce"),
        magerr=pd.to_numeric(raw[ecol], errors="coerce"),
        raw_filter=raw[fcol].astype(str).str.strip()))
    if str(tcol).strip().lower() == "jd" or d["mjd"].median() > 2.4e6:
        d["mjd"] -= 2400000.5
    if ucol is not None:
        flag = raw[ucol].astype(str).str.strip().str.lower().isin(["1", "true", "t", "yes", "y"])
        print(f"  dropping {int(flag.sum())} upper limits")
        d = d[~flag.to_numpy()]
    n0 = len(d)
    d = d.dropna(subset=["mjd", "mag", "magerr"])
    d = d[d["magerr"] > 0]
    if len(d) < n0:
        print(f"  dropping {n0 - len(d)} rows without a valid time / mag / error")

    d["filter"] = d["raw_filter"].str.lower().map(FILTER_ALIAS)
    unknown = sorted(set(d.loc[d["filter"].isna(), "raw_filter"]))
    if unknown:
        print(f"  ignoring filters not used in the fit: {unknown}")
    d = d.dropna(subset=["filter"])
    if d.empty:
        raise SystemExit("no g / r / i detections left")
    d["origin"] = "external"

    os.makedirs(config.EXT_CSV_DIR, exist_ok=True)
    out = os.path.join(config.EXT_CSV_DIR, f"{name}.csv")
    d.sort_values("mjd")[["mjd", "mag", "magerr", "filter", "origin"]].to_csv(out, index=False)
    print(f"  photometry -> {out}")
    for f, n in d["filter"].value_counts().sort_index().items():
        print(f"     {f:6s} {n:4d} points")
    return out


# ---------------------------------------------------------------- 2. fit
def fit_all(name, sn_type, kernels, left, right):
    import run                                   # TensorFlow / gpflow load here
    if left is None or right is None:
        dl, dr = run.DEFAULT_WINDOW.get(sn_type, run.DEFAULT_WINDOW_OTHER)
        left = dl if left is None else left
        right = dr if right is None else right
    print(f"  fit window: phase {-left:+.0f} to {right:+.0f} d  (peak = brightest g/r point)")
    bics = {}
    for k in kernels:
        print(f"\n--- {name}  {k} ---")
        try:
            _, m = run.fit_object(name, k, "constant", bands_mode="gri",
                                  left=left, right=right, merge=True)
            bics[k] = m["BIC"]
        except (Exception, SystemExit) as e:
            print(f"  {k}: FAILED ({e})")
    return bics, left, right


def existing_bics(name):
    out = {}
    for k in KERNELS:
        p = os.path.join(config.EXT_JSON_DIR, f"{name}_{k}_constant.json")
        if os.path.exists(p):
            out[k] = float(json.load(open(p))["BIC"])
    return out


# ---------------------------------------------------------------- 3. record
def save_event(rec):
    cols = ["name", "type", "z", "A_V", "kernel", "left", "right", "source"]
    old = (pd.read_csv(config.EXT_EVENTS, dtype=str).fillna("")
           if os.path.exists(config.EXT_EVENTS) else pd.DataFrame(columns=cols))
    if len(old):                                      # keep earlier values unless replaced
        prev = old[old["name"] == rec["name"]]
        if len(prev):
            for c in cols:
                if rec.get(c) in (None, "") and c in prev.columns:
                    rec[c] = prev.iloc[0][c]
        old = old[old["name"] != rec["name"]]
    new = pd.concat([old, pd.DataFrame([{c: rec.get(c, "") for c in cols}])], ignore_index=True)
    os.makedirs(config.EXT_ROOT, exist_ok=True)
    new.to_csv(config.EXT_EVENTS, index=False)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--name", required=True, help="event name, e.g. SN2024agi")
    ap.add_argument("--csv", help="photometry CSV from the other survey")
    ap.add_argument("--type", default="", help='e.g. "SN Ic", "Ibn", "Icn" (sets the default '
                                               'window and its class in the comparison plots)')
    ap.add_argument("--z", type=float, default=None, help="redshift (needed for luminosities)")
    ap.add_argument("--av", type=float, default=None, help="Milky Way A_V (optional)")
    ap.add_argument("--left", type=float, default=None, help="days before peak to keep")
    ap.add_argument("--right", type=float, default=None, help="days after peak to keep")
    ap.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    ap.add_argument("--kernel", choices=KERNELS, default=None,
                    help="use this kernel instead of the lowest-BIC one")
    ap.add_argument("--skip-fit", action="store_true",
                    help="reuse existing fits (e.g. to change --kernel and re-measure)")
    a = ap.parse_args()

    name = re.sub(r"[^A-Za-z0-9_.-]", "", a.name)
    if name != a.name:
        print(f"using name '{name}' (spaces / symbols removed)")

    a.type = canonical_type(a.type)
    if a.type:
        print(f"type: {a.type}")

    # every fit / reconstruction of this event reads and writes the external folders
    config.CSV_DIR = config.EXT_CSV_DIR
    config.JSON_DIR = config.EXT_JSON_DIR
    config.FIG_DIR = config.EXT_FIG_DIR

    if not a.skip_fit:
        if not a.csv:
            ap.error("--csv is required (or use --skip-fit to reuse existing fits)")
        if a.z is None:
            print("WARNING: no --z given -> no absolute magnitudes or rest-frame times")
        print(f"\n[1] preparing {a.csv}")
        prepare(name, a.csv)
        print(f"\n[2] fitting {len(a.kernels)} kernels")
        bics, left, right = fit_all(name, a.type, a.kernels, a.left, a.right)
    else:
        bics, left, right = existing_bics(name), a.left, a.right

    if not bics:
        raise SystemExit("no successful fits for this event")
    kernel = a.kernel or min(bics, key=bics.get)
    if kernel not in bics:
        raise SystemExit(f"no fit for kernel {kernel}; have {sorted(bics)}")
    print("\n[3] kernels (BIC, lower is better):")
    for k in sorted(bics, key=bics.get):
        print(f"     {k:14s} {bics[k]:10.1f}{'   <- used' if k == kernel else ''}")

    save_event(dict(name=name, type=a.type, kernel=kernel,
                    z="" if a.z is None else a.z, A_V="" if a.av is None else a.av,
                    left="" if left is None else left, right="" if right is None else right,
                    source=a.csv or ""))

    print(f"\n[4] measuring with the population code")
    subprocess.run([sys.executable, os.path.join(HERE, "measure_population.py"),
                    "--external", name], check=True)

    print(f"\nfit plots : {config.EXT_FIG_DIR}/{name}_<kernel>_constant.png")
    print(f"measured  : {config.EXT_MEAS}")
    print(f"compare   : python plot_sne.py --kind scatter --x fwhm_r --y M_rest_g --compare {name}")


if __name__ == "__main__":
    main()