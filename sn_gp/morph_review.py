"""
morph_review.py  --  web app for classifying light-curve MORPHOLOGY, class by class.

    python morph_review.py                       # http://localhost:5002
    ssh -L 5002:localhost:5002 ariywagh@prospero...
    python morph_review.py --prerender           # draw every light-curve card now
    python morph_review.py --prerender --cls Ibn # ... only one class

CARDS PAGE  pick a class from the dropdown (every class in
            population_measurements.csv, incl. Ibn and Icn). Each event is a card:
            its name, IAU (ZTF), first, then its g/r/i light curve (mag + flux) and
            what is tagged so far. "untagged only" hides finished events.
EVENT PAGE  click a card: primary shape, features, data below r-peak +1.5 mag,
            very-bad flag and notes (as before), plus the event's FIT-REVIEW REMARK
            from fit_review.csv (for the kernel the measurement used), which you
            can overwrite; it is written back to fit_review.csv.

Writes fit/morphology_review.csv  (ZTFID, shape, features, below15, very_bad, notes)
Edits  fit/fit_review.csv         (remark column only; verdicts are untouched)
Light-curve cards are cached in fit/morph_png/ (delete it after refitting).
"""

import os
import io
import csv
import json
import argparse
import threading
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, request, redirect, url_for, render_template_string, send_file

import config
import reconstruct

PORT = 5002
MEAS = os.path.join(config.FIT_ROOT, "population_measurements.csv")
OUT = os.path.join(config.FIT_ROOT, "morphology_review.csv")
REVIEW = os.path.join(config.FIT_ROOT, "fit_review.csv")
BTS = os.path.expanduser("~/GP_SN/BTS_SESN.csv")             # IAU names (as review_fits)
PNG_CACHE = os.path.join(config.FIT_ROOT, "morph_png")
os.makedirs(PNG_CACHE, exist_ok=True)

CLASS_ORDER = ["SN Ic", "SN Ib", "SN Ic-BL", "SLSN-I", "SN Ibn", "SN Icn"]  # rest follow A-Z
F0_mJy = 3631e3
REF_DROP_MAG = 1.5          # reference line: peak + this many mag (fainter)

SHAPES = [
    ("single",     "Single smooth peak (normal)"),
    ("double",     "Double peak"),
    ("earlybump",  "Early bump then main peak (shock cooling?)"),
    ("plateau",    "Plateau / flat top"),
    ("linear",     "Linear decline (no clear peak curvature)"),
    ("irregular",  "Irregular / no clean shape"),
    ("unclear",    "Too sparse to judge"),
]
FEATURES = [
    ("bumpy",       "Bumpy / undulating"),
    ("shoulder",    "Shoulder or knee on decline"),
    ("rebright",    "Late re-brightening"),
    ("sharp",       "Sharp / narrow peak"),
    ("broad",       "Broad / rounded peak"),
    ("fastdecline", "Fast decline"),
    ("slowtail",    "Slow, shallow tail"),
    ("asymmetric",  "Strongly asymmetric (fast rise, slow fade)"),
    ("colorodd",    "g and r shapes disagree"),
    ("noisy",       "Noisy / poor sampling"),
]

BAND_COLOR = {"g": "#1b9e2f", "r": "#d62728", "i": "#8c564b"}
GRI = ("g", "r", "i")

SHOW_PARAMS = [
    ("type", "Type", "{}"), ("z", "Redshift", "{:.4f}"),
    ("kernel", "Kernel", "{}"),
    ("g_filter", "g filter", "{}"), ("r_filter", "r filter", "{}"),
    ("fwhm_r", "FWHM r (rest)", "{:.1f} d"),
    ("fwhm_g", "FWHM g (rest)", "{:.1f} d"),
    ("rise_r", "rise r (rest)", "{:.1f} d"),
    ("fade_r", "fade r (rest)", "{:.1f} d"),
    ("rise_frac_r", "rise / FWHM (r)", "{:.2f}"),
    ("M_rest_g", "M rest-g (K)", "{:.2f}"),
    ("M_rest_g_mw", "M rest-g (K+MW)", "{:.2f}"),
    ("M_r", "M_r (obs)", "{:.2f}"), ("M_g", "M_g (obs)", "{:.2f}"),
    ("color_at_rpeak", "g-r at r-peak", "{:.3f}"),
    ("color_10d", "g-r at +10d", "{:.3f}"),
    ("dt_peak_g_minus_r", "dt_gr", "{:.2f} d"),
    ("dm15_r", "dm15 r", "{:.2f}"),
    ("tail_slope_r", "tail slope r", "{:.4f} mag/d"),
    ("fwhm_ratio_gr", "FWHM g/r", "{:.2f}"),
    ("color_rate", "d(g-r)/dt", "{:.4f} mag/d"),
]
FLAG_PARAMS = [
    ("r_is_limit", "r FWHM is a LOWER LIMIT"),
    ("g_is_limit", "g FWHM is a LOWER LIMIT"),
    ("kcorr_wave_extrap", "M_rest_g from wavelength EXTRAPOLATION"),
]

COLS = ["ZTFID", "shape", "features", "below15", "very_bad", "notes"]
app = Flask(__name__)
_GP_LOCK = threading.Lock()      # GP reconstruction + matplotlib: one at a time


# ---- events and classes --------------------------------------------------
def load_events():
    df = pd.read_csv(MEAS)
    df["ZTFID"] = df["ZTFID"].astype(str)
    df["type"] = df["type"].fillna("?").astype(str)
    return df.sort_values("ZTFID").reset_index(drop=True)

def classes(df):
    """[(class, n_events)]: the usual classes first, then any others A-Z."""
    n = df["type"].value_counts()
    order = [c for c in CLASS_ORDER if c in n] + sorted(c for c in n.index if c not in CLASS_ORDER)
    return [(c, int(n[c])) for c in order]

def in_class(df, cls):
    return df if cls == "all" else df[df["type"] == cls]

def match_class(name, df):
    """'Ibn', 'sn ibn', 'SN Ibn' -> 'SN Ibn'; 'all' stays 'all'."""
    name = " ".join(str(name).split())
    if name.lower() == "all":
        return "all"
    for c, _ in classes(df):
        cl = c.lower()
        if name.lower() in (cl, cl[3:] if cl.startswith("sn ") else cl):
            return c
    raise SystemExit(f"no class '{name}'; classes: {', '.join(c for c, _ in classes(df))}")

def _s(v):
    """Cell -> clean string ('' for NaN)."""
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

_IAU = {"mtime": None, "map": {}}

def iau_names():
    if not os.path.exists(BTS):
        return {}
    mt = os.path.getmtime(BTS)
    if _IAU["mtime"] != mt:
        b = pd.read_csv(BTS, dtype=str).fillna("")
        m = {}
        if "IAUID" in b.columns and "ZTFID" in b.columns:
            for z, iau in zip(b["ZTFID"].str.strip(), b["IAUID"].str.strip()):
                if iau not in ("", "-", "nan", "None"):
                    m[z] = iau
        _IAU.update(mtime=mt, map=m)
    return _IAU["map"]

def display_name(z):
    iau = iau_names().get(z, "")
    return f"{iau} ({z})" if iau else z


# ---- morphology tags -------------------------------------------------------
def load_tags():
    tags = {}
    if os.path.exists(OUT):
        d = pd.read_csv(OUT, dtype=str).fillna("")
        for _, r in d.iterrows():
            tags[r["ZTFID"]] = {c: r.get(c, "") for c in COLS if c != "ZTFID"}
    return tags

def save_tag(ztfid, rec):
    tags = load_tags()
    tags[ztfid] = rec
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS)
        for k, v in sorted(tags.items()):
            w.writerow([k] + [v.get(c, "") for c in COLS[1:]])

def is_tagged(t):
    return bool(t.get("shape") or t.get("features") or t.get("notes"))


# ---- fit-review remarks (fit_review.csv: group, ZTFID, remark, verdict) ------
def _kernel_of(group):
    return str(group).replace("_constant", "")

def load_remarks():
    """ZTFID -> [(kernel, remark, verdict)]"""
    out = {}
    if os.path.exists(REVIEW):
        d = pd.read_csv(REVIEW, dtype=str).fillna("")
        for _, r in d.iterrows():
            out.setdefault(r["ZTFID"], []).append(
                (_kernel_of(r["group"]), r.get("remark", ""), r.get("verdict", "")))
    return out

def remark_for(remarks, z, kernel):
    """(remark, verdict) of this event's kernel; ('', '') if none."""
    return next(((rm, vd) for k, rm, vd in remarks.get(z, []) if k == kernel), ("", ""))

def save_remark(z, kernel, remark):
    """Overwrite the remark of (event, kernel) in fit_review.csv. Verdicts, other
       rows and other columns are kept; the row is created if it is missing."""
    cols = ["group", "ZTFID", "remark", "verdict"]
    d = (pd.read_csv(REVIEW, dtype=str).fillna("") if os.path.exists(REVIEW)
         else pd.DataFrame(columns=cols))
    for c in cols:
        if c not in d.columns:
            d[c] = ""
    hit = (d["ZTFID"] == z) & (d["group"].map(_kernel_of) == kernel)
    if hit.any():
        d.loc[hit, "remark"] = remark
    elif remark:
        new = pd.DataFrame([dict(group=f"{kernel}_constant", ZTFID=z, remark=remark, verdict="")])
        d = pd.concat([d, new], ignore_index=True)
    else:
        return
    tmp = REVIEW + ".tmp"
    d.to_csv(tmp, index=False)
    os.replace(tmp, REVIEW)                 # never leaves a half-written file

def _clean(text):
    return str(text).replace("\r\n", "\n").strip()


# ---- light-curve helpers -------------------------------------------------
def _letter(b):
    n = str(b).split("::")[-1]
    for p in ("sdss", "ztf", "atlas", "ps1"):
        if n.startswith(p):
            n = n[len(p):]
    return n[:1].lower() if n else "?"

def _flux_to_mag(f):
    f = np.asarray(f, float)
    out = np.full_like(f, np.nan)
    ok = f > 0
    out[ok] = -2.5 * np.log10(f[ok] / F0_mJy)
    return out

def _gri_bands(fit, g_filter, r_filter):
    allb = list(fit.obj["bands"])
    sel = [b for b in (g_filter, r_filter) if b and b in allb]
    sel += [b for b in allb if _letter(b) == "i" and b not in sel]
    if not sel:
        sel = [b for b in allb if _letter(b) in GRI]
    return sel

def _r_peak_and_coverage(fit, rband):
    """Return (peak_mag, peak_phase, peak_flux, has_data_below_ref) for r."""
    if rband is None:
        return np.nan, np.nan, np.nan, None
    ph, fl, _ = fit.band_data(rband)
    if ph.size == 0:
        return np.nan, np.nan, np.nan, None
    tg, mu, _ = fit.predict_band(rband, n=1500)
    m = _flux_to_mag(mu)
    if not np.any(np.isfinite(m)):
        return np.nan, np.nan, np.nan, None
    ipk = int(np.nanargmin(m))
    mpk, tpk, fpk = float(m[ipk]), float(tg[ipk]), float(mu[ipk])
    ref = mpk + REF_DROP_MAG
    dm = _flux_to_mag(fl)
    faded = (ph > tpk) & np.isfinite(dm) & (dm >= ref)
    return mpk, tpk, fpk, bool(np.any(faded))


# ---- plotting -----------------------------------------------------------
def _panel_mag(ax, fit, bands, ref_mag, tpk):
    yvals = []
    for b in bands:
        col = BAND_COLOR.get(_letter(b), "grey")
        tg, mu, sd = fit.predict_band(b, n=600)
        m = _flux_to_mag(mu)
        m_lo, m_hi = _flux_to_mag(mu + sd), _flux_to_mag(mu - sd)
        good = np.isfinite(m)
        if good.any():
            ax.plot(tg[good], m[good], color=col, lw=1.6, label=str(b))
            yvals.append(m[good])
            bo = good & np.isfinite(m_lo) & np.isfinite(m_hi)
            if bo.any():
                ax.fill_between(tg[bo], m_lo[bo], m_hi[bo], color=col,
                                alpha=0.18, lw=0)
        ph, fl, fe = fit.band_data(b)
        mm = _flux_to_mag(fl)
        with np.errstate(invalid="ignore", divide="ignore"):
            me = (2.5 / np.log(10)) * (np.asarray(fe, float) / np.asarray(fl, float))
        ok = np.isfinite(mm)
        if ok.any():
            ax.errorbar(np.asarray(ph)[ok], mm[ok], yerr=np.abs(me)[ok], fmt="o",
                        ms=4, color=col, mfc="white", mec=col, elinewidth=0.8,
                        capsize=2, zorder=3)
            yvals.append(mm[ok])
    if np.isfinite(ref_mag):
        ax.axhline(ref_mag, color="k", ls="--", lw=1.4, alpha=0.8)
        ax.text(0.01, ref_mag, f" r-peak +{REF_DROP_MAG} mag", va="bottom",
                ha="left", fontsize=9, transform=ax.get_yaxis_transform())
        yvals.append(np.array([ref_mag]))
    if np.isfinite(tpk):
        ax.axvline(tpk, color="k", ls=":", lw=1.0, alpha=0.5)
    if yvals:
        v = np.concatenate(yvals); v = v[np.isfinite(v)]
        lo, hi = float(v.min()), float(v.max())
        pad = 0.08 * (hi - lo if hi > lo else 1.0)
        ax.set_ylim(hi + pad, lo - pad)
    ax.set_xlabel("phase [days]"); ax.set_ylabel("apparent magnitude (AB)")
    ax.set_title("magnitude space (g/r/i)", fontsize=12)
    ax.legend(fontsize=9, loc="best"); ax.grid(alpha=0.2)

def _panel_flux(ax, fit, bands, ref_flux=np.nan, tpk=np.nan):
    for b in bands:
        col = BAND_COLOR.get(_letter(b), "grey")
        tg, mu, sd = fit.predict_band(b, n=600)
        ax.plot(tg, mu, color=col, lw=1.6, label=str(b))
        ax.fill_between(tg, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        ph, fl, fe = fit.band_data(b)
        ax.errorbar(ph, fl, yerr=fe, fmt="o", ms=4, color=col, mfc="white",
                    mec=col, elinewidth=0.8, capsize=2, zorder=3)
    if np.isfinite(ref_flux):
        ax.axhline(ref_flux, color="k", ls="--", lw=1.4, alpha=0.8)
        ax.text(0.01, ref_flux, f" r-peak -{REF_DROP_MAG} mag", va="bottom",
                ha="left", fontsize=9, transform=ax.get_yaxis_transform())
    if np.isfinite(tpk):
        ax.axvline(tpk, color="k", ls=":", lw=1.0, alpha=0.5)
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("phase [days]"); ax.set_ylabel("flux [mJy]")
    ax.set_title("flux space (g/r/i)", fontsize=12)
    ax.legend(fontsize=9, loc="best"); ax.grid(alpha=0.2)

def render(z, kernel, g_filter, r_filter):
    """Light-curve card (PNG) + automatic 'data below r-peak +1.5 mag' flag.
       Both are cached in morph_png/; returns (png_path, 'yes' / 'no' / '?')."""
    png = os.path.join(PNG_CACHE, f"{z}_{kernel}.png")
    meta = png[:-4] + ".json"
    if os.path.exists(png) and os.path.exists(meta):
        return png, json.load(open(meta)).get("below15", "?")
    with _GP_LOCK:
        if os.path.exists(png) and os.path.exists(meta):          # drawn while waiting
            return png, json.load(open(meta)).get("below15", "?")
        fit = reconstruct.load_fit(
            os.path.join(config.JSON_DIR, f"{z}_{kernel}_constant.json"))
        bands = _gri_bands(fit, g_filter, r_filter)
        rb = r_filter if (r_filter and r_filter in fit.obj["bands"]) else \
             next((b for b in bands if _letter(b) == "r"), None)
        mpk, tpk, fpk, has = _r_peak_and_coverage(fit, rb)
        ref = mpk + REF_DROP_MAG if np.isfinite(mpk) else np.nan
        ref_flux = fpk * 10 ** (-REF_DROP_MAG / 2.5) if np.isfinite(fpk) else np.nan

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
        _panel_mag(axes[0], fit, bands, ref, tpk)
        _panel_flux(axes[1], fit, bands, ref_flux, tpk)
        fig.suptitle(f"{display_name(z)}   kernel = {kernel}", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(png, dpi=110); plt.close(fig)
        below = "yes" if has else ("no" if has is False else "?")
        with open(meta, "w") as f:
            json.dump({"below15": below}, f)
    return png, below

def _render_row(r):
    return render(r["ZTFID"], _s(r["kernel"]), _s(r.get("g_filter")), _s(r.get("r_filter")))

def cached_below15(z, kernel):
    meta = os.path.join(PNG_CACHE, f"{z}_{kernel}.json")
    return json.load(open(meta)).get("below15", "") if os.path.exists(meta) else ""


# ---- templates ----------------------------------------------------------
STYLE = """
 body{font-family:system-ui,Arial,sans-serif;margin:14px;background:#fafafa}
 .top{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px}
 .title{font-size:21px;font-weight:700}
 .name{font-size:21px;font-weight:700}
 .chip{background:#eee;border-radius:10px;padding:2px 9px;font-size:13px}
 .bad{background:#c62828;color:#fff}
 .done{color:#2e7d32;font-weight:700}
 select,input[type=text]{padding:5px;font-size:15px}
 button,input[type=submit]{padding:7px 14px;font-size:15px;cursor:pointer}
"""

GRID = """
<!doctype html><html><head><meta charset="utf-8">
<title>Morphology - {{ cls_label }}</title>
<style>""" + STYLE + """
 .cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:12px}
 .card{background:#fff;border:1px solid #ddd;border-left:5px solid #ddd;border-radius:6px;
       padding:8px 10px;text-decoration:none;color:#222;display:block}
 .card:hover{border-color:#1565c0;box-shadow:0 1px 6px rgba(0,0,0,.18)}
 .card.tagged{border-left-color:#2e7d32}
 .card.verybad{border-left-color:#c62828}
 .nm{font-weight:700;font-size:16px}
 .meta{font-size:12px;color:#666;margin:1px 0 6px}
 .card img{width:100%;min-height:150px;background:#f1f1f1;border:1px solid #eee}
 .tags{font-size:12.5px;margin-top:6px;line-height:1.7}
 .t{background:#e8f5e9;border-radius:8px;padding:1px 7px;margin-right:3px}
 .tb{background:#c62828;color:#fff;border-radius:8px;padding:1px 7px;margin-right:3px}
 .rm{color:#6a1b9a}
</style></head><body>
<div class="top">
  <span class="title">Morphology review</span>
  <form method="get" action="{{ url_for('grid') }}">
    <select name="cls" onchange="this.form.submit()">
      <option value="all" {% if cls == 'all' %}selected{% endif %}>All classes ({{ n_all }})</option>
      {% for c, n in classes %}
      <option value="{{ c }}" {% if c == cls %}selected{% endif %}>{{ c }} ({{ n }})</option>
      {% endfor %}
    </select>
    <label><input type="checkbox" name="untagged" value="1" {% if untagged %}checked{% endif %}
           onchange="this.form.submit()"> untagged only</label>
  </form>
  <span class="chip">{{ n_tagged }} / {{ n_class }} tagged</span>
  <form method="get" action="{{ url_for('goto') }}" style="margin-left:auto">
    <input type="hidden" name="cls" value="{{ cls }}">
    <input type="text" name="q" placeholder="ZTF or IAU name" size="18">
    <input type="submit" value="go">
  </form>
  <a href="{{ url_for('summary') }}">summary</a>
</div>
<div class="cards">
{% for c in cards %}
  <a class="card {% if c.very_bad %}verybad{% elif c.tagged %}tagged{% endif %}"
     href="{{ url_for('event', z=c.z, cls=cls) }}">
    <div class="nm">{{ c.name }}</div>
    <div class="meta">{{ c.type }} &middot; kernel {{ c.kernel }}</div>
    <img loading="lazy" src="{{ url_for('plot', z=c.z) }}" alt="light curve of {{ c.z }}">
    <div class="tags">
      {% if c.very_bad %}<span class="tb">very bad</span>{% endif %}
      {% if c.shape %}<span class="t">{{ c.shape }}</span>{% endif %}
      {% for f in c.features %}<span class="t">{{ f }}</span>{% endfor %}
      {% if c.below15 %}<span class="t">below +1.5 mag: {{ c.below15 }}</span>{% endif %}
      {% if c.notes %}<div>notes: {{ c.notes }}</div>{% endif %}
      {% if c.remark %}<div class="rm">fit review: {{ c.remark }}</div>{% endif %}
    </div>
  </a>
{% else %}
  <p>No events to show.</p>
{% endfor %}
</div>
</body></html>
"""

EVENT = """
<!doctype html><html><head><meta charset="utf-8">
<title>{{ name }} - morphology</title>
<style>""" + STYLE + """
 .wrap{display:flex;gap:16px;align-items:flex-start}
 .left{flex:3;min-width:0}
 .left img{width:100%;border:1px solid #ddd;background:#fff}
 .side{flex:1;min-width:320px}
 .stats{margin-top:12px;background:#fff;border:1px solid #ddd;padding:10px}
 .stats h3{margin:0 0 8px 0;font-size:14px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:2px 16px}
 .kv{display:flex;justify-content:space-between;border-bottom:1px solid #f0f0f0;
     padding:2px 0;font-size:13px}
 .kv .k{color:#555} .kv .v{font-weight:600}
 .flag{background:#ffe9e9;color:#a00;border-radius:6px;padding:3px 7px;
       font-size:12px;display:inline-block;margin:2px 4px 2px 0}
 fieldset{border:1px solid #ddd;background:#fff;margin:10px 0;padding:8px}
 legend{font-weight:700;font-size:14px}
 label{display:block;font-size:14px;padding:3px 0;cursor:pointer}
 .feat label{display:inline-block;width:48%}
 .inline label{display:inline-block;margin-right:14px}
 .auto{font-size:12px;color:#666;margin-left:4px}
 .nav{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}
 .save{background:#2e7d32;color:#fff;border:0;border-radius:5px}
 textarea{width:98%;font-size:14px;padding:6px;font-family:inherit}
 input[type=text].full{width:98%}
 .hint{font-size:12px;color:#8d6e00;margin-top:4px}
 .other{font-size:12px;color:#555;margin-top:6px}
 a.back{font-size:15px;text-decoration:none}
</style></head><body>

<div class="top">
  <a class="back" href="{{ url_for('grid', cls=cls) }}">&larr; {{ cls_label }} cards</a>
  <span class="name">{{ name }}</span>
  <span class="chip">{{ i + 1 }} / {{ n }} in {{ cls_label }}</span>
  <span class="chip">{{ row['type'] }}</span>
  <span class="chip">z = {{ zstr }}</span>
  {% if tagged %}<span class="done">tagged &#10003;</span>{% endif %}
  {% if cur.very_bad == 'yes' %}<span class="chip bad">VERY BAD - excluded</span>{% endif %}
  <form method="get" action="{{ url_for('goto') }}" style="margin-left:auto">
    <input type="hidden" name="cls" value="{{ cls }}">
    <input type="text" name="q" placeholder="ZTF or IAU name" size="16">
    <input type="submit" value="go">
  </form>
</div>

<div class="wrap">
  <div class="left">
    <img src="{{ url_for('plot', z=z) }}">
    <div class="stats">
      <h3>Measured parameters</h3>
      {% for col, lab in flags %}{% if row[col] == True %}
        <div class="flag">{{ lab }}</div>
      {% endif %}{% endfor %}
      <div class="grid">
        {% for lab, val in params %}
        <div class="kv"><span class="k">{{ lab }}</span><span class="v">{{ val }}</span></div>
        {% endfor %}
      </div>
    </div>
  </div>

  <div class="side">
    <form method="post" action="{{ url_for('save') }}">
      <input type="hidden" name="ztfid" value="{{ z }}">
      <input type="hidden" name="cls" value="{{ cls }}">
      <input type="hidden" name="kernel" value="{{ kernel }}">
      <input type="hidden" name="remark_orig" value="{{ remark }}">

      <fieldset><legend>Primary shape</legend>
        {% for key, lab in shapes %}
        <label><input type="radio" name="shape" value="{{ key }}"
          {% if cur.shape == key %}checked{% endif %}> {{ lab }}</label>
        {% endfor %}
      </fieldset>

      <fieldset class="feat"><legend>Features (any)</legend>
        {% for key, lab in features %}
        <label><input type="checkbox" name="features" value="{{ key }}"
          {% if key in cur_features %}checked{% endif %}> {{ lab }}</label>
        {% endfor %}
      </fieldset>

      <fieldset class="inline">
        <legend>Data below r-peak +{{ ref_drop }} mag (fading side)?</legend>
        <label><input type="radio" name="below15" value="yes"
          {% if below15 == 'yes' %}checked{% endif %}> yes</label>
        <label><input type="radio" name="below15" value="no"
          {% if below15 == 'no' %}checked{% endif %}> no</label>
        <span class="auto">(auto: {{ auto_below }})</span>
      </fieldset>

      <fieldset class="inline"><legend>Very bad event? (excluded from all plots)</legend>
        <label><input type="radio" name="very_bad" value="no"
          {% if cur.very_bad != 'yes' %}checked{% endif %}> no</label>
        <label><input type="radio" name="very_bad" value="yes"
          {% if cur.very_bad == 'yes' %}checked{% endif %}> yes</label>
      </fieldset>

      <fieldset><legend>Morphology notes</legend>
        <input class="full" type="text" name="notes" value="{{ cur.notes }}">
      </fieldset>

      <fieldset><legend>Fit-review remark ({{ kernel }}{% if verdict %}, verdict: {{ verdict }}{% endif %})</legend>
        <textarea name="remark" rows="3">{{ remark }}</textarea>
        <div class="hint">Saved back to fit_review.csv. A remark containing "epoch" or
          "half_r" drops the event at the next measure_population.py run.</div>
        {% if others %}<div class="other">other kernels:
          {% for k, rm, vd in others %}<br><b>{{ k }}</b>{% if vd %} ({{ vd }}){% endif %}: {{ rm or '-' }}{% endfor %}
        </div>{% endif %}
      </fieldset>

      <div class="nav">
        <button type="submit" name="go" value="prev">&larr; Prev</button>
        <button class="save" type="submit" name="go" value="savenext">Save &amp; Next</button>
        <button type="submit" name="go" value="stay">Save</button>
        <button type="submit" name="go" value="skip">Skip &rarr;</button>
        <button type="submit" name="go" value="cards">Save &amp; back to cards</button>
      </div>
    </form>
  </div>
</div>
</body></html>
"""


# ---- routes -------------------------------------------------------------
def _cls_label(cls):
    return "all classes" if cls == "all" else cls

@app.route("/")
def home():
    return redirect(url_for("grid"))

@app.route("/grid")
def grid():
    df = load_events()
    cl = classes(df)
    cls = request.args.get("cls") or (cl[0][0] if cl else "all")
    if cls != "all" and cls not in dict(cl):
        cls = "all"
    untagged = request.args.get("untagged") == "1"
    tags, rem = load_tags(), load_remarks()
    sub = in_class(df, cls)
    cards = []
    for _, r in sub.iterrows():
        z = r["ZTFID"]; t = tags.get(z, {})
        if untagged and is_tagged(t):
            continue
        kernel = _s(r["kernel"])
        cards.append(dict(
            z=z, name=display_name(z), type=r["type"], kernel=kernel,
            tagged=is_tagged(t), very_bad=t.get("very_bad") == "yes",
            shape=t.get("shape", ""),
            features=[f for f in (t.get("features") or "").split(";") if f],
            below15=t.get("below15") or "", notes=t.get("notes", ""),
            remark=remark_for(rem, z, kernel)[0]))
    return render_template_string(
        GRID, cls=cls, cls_label=_cls_label(cls), classes=cl, n_all=len(df),
        untagged=untagged, cards=cards, n_class=len(sub),
        n_tagged=sum(is_tagged(tags.get(z, {})) for z in sub["ZTFID"]))

@app.route("/event/<z>")
def event(z):
    df = load_events()
    cls = request.args.get("cls", "all")
    if not (df["ZTFID"] == z).any():
        return f"unknown event {z}", 404
    row = df[df["ZTFID"] == z].iloc[0]
    order = list(in_class(df, cls)["ZTFID"])
    if z not in order:                              # opened from another class
        cls = row["type"]; order = list(in_class(df, cls)["ZTFID"])
    i = order.index(z)
    kernel = _s(row["kernel"])

    tags = load_tags()
    cur = tags.get(z, dict(shape="", features="", below15="", very_bad="", notes=""))
    try:
        _, auto_below = _render_row(row)
    except Exception:
        auto_below = "?"
    below15 = cur.get("below15") or auto_below      # a saved value wins

    rem = load_remarks()
    remark, verdict = remark_for(rem, z, kernel)
    others = [(k, rm, vd) for k, rm, vd in rem.get(z, []) if k != kernel and (rm or vd)]

    params = []
    for col, lab, fmt in SHOW_PARAMS:
        if col not in df.columns:
            continue
        v = row[col]
        try:
            s = fmt.format(v) if pd.notna(v) and v != "" else "--"
        except (ValueError, TypeError):
            s = str(v) if pd.notna(v) else "--"
        params.append((lab, s))
    zv = row.get("z", np.nan)
    zstr = f"{zv:.4f}" if isinstance(zv, (int, float)) and np.isfinite(zv) else "?"

    return render_template_string(
        EVENT, z=z, name=display_name(z), row=row, kernel=kernel, cls=cls,
        cls_label=_cls_label(cls), i=i, n=len(order), zstr=zstr,
        shapes=SHAPES, features=FEATURES, cur=cur,
        cur_features=(cur.get("features") or "").split(";"),
        params=params, flags=[(c, l) for c, l in FLAG_PARAMS if c in df.columns],
        ref_drop=REF_DROP_MAG, below15=below15, auto_below=auto_below,
        remark=remark, verdict=verdict, others=others, tagged=is_tagged(cur))

@app.route("/plot/<z>")
def plot(z):
    df = load_events()
    r = df[df["ZTFID"] == z]
    if r.empty:
        return "unknown event", 404
    try:
        path, _ = _render_row(r.iloc[0])
    except Exception as e:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.text(0.5, 0.5, f"plot failed:\n{e}", ha="center", va="center",
                fontsize=9, wrap=True); ax.axis("off")
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100)
        plt.close(fig); buf.seek(0)
        return send_file(buf, mimetype="image/png")
    return send_file(path, mimetype="image/png")

@app.route("/save", methods=["POST"])
def save():
    f = request.form
    z, cls, go = f["ztfid"], f.get("cls", "all"), f.get("go", "savenext")
    if go != "skip":
        save_tag(z, dict(
            shape=f.get("shape", ""),
            features=";".join(f.getlist("features")),
            below15=f.get("below15", ""),
            very_bad=f.get("very_bad", "no"),
            notes=f.get("notes", "")))
        new = _clean(f.get("remark", ""))
        kernel = f.get("kernel", "").strip()
        if kernel and new != _clean(f.get("remark_orig", "")):   # only if you changed it
            save_remark(z, kernel, new)
    if go == "cards":
        return redirect(url_for("grid", cls=cls))
    order = list(in_class(load_events(), cls)["ZTFID"])
    i = order.index(z) if z in order else 0
    if go == "stay":
        return redirect(url_for("event", z=z, cls=cls))
    if go == "prev":
        return redirect(url_for("event", z=order[max(0, i - 1)], cls=cls))
    if i + 1 >= len(order):                                  # end of class -> cards
        return redirect(url_for("grid", cls=cls))
    return redirect(url_for("event", z=order[i + 1], cls=cls))

@app.route("/goto")
def goto():
    q = (request.args.get("q") or "").strip().lower()
    cls = request.args.get("cls", "all")
    if not q:
        return redirect(url_for("grid", cls=cls))
    df = load_events()
    iau = iau_names()
    names = {z: f"{z} {iau.get(z, '')}".lower() for z in df["ZTFID"]}
    hits = [z for z, n in names.items() if q in n]
    if not hits:
        return redirect(url_for("grid", cls=cls))
    exact = [z for z in hits if q in (z.lower(), iau.get(z, "").lower())]
    return redirect(url_for("event", z=(exact or hits)[0], cls=cls))

@app.route("/summary")
def summary():
    from collections import Counter
    tags = load_tags(); df = load_events()
    lines = [f"tagged {sum(is_tagged(t) for t in tags.values())} / {len(df)} events", ""]
    lines.append("by class (tagged / events):")
    for c, n in classes(df):
        nt = sum(is_tagged(tags.get(z, {})) for z in in_class(df, c)["ZTFID"])
        lines.append(f"  {c:14s} {nt:4d} / {n}")
    lines.append("")
    for field, title in (("shape", "primary shape"), ("below15", "data below +1.5 mag"),
                         ("very_bad", "very bad (excluded)")):
        c = Counter(v.get(field, "") for v in tags.values() if v.get(field))
        lines.append(f"{title}:")
        for k, n in c.most_common():
            lines.append(f"  {k:12s} {n}")
        lines.append("")
    feat = Counter(f for v in tags.values()
                   for f in (v.get("features") or "").split(";") if f)
    lines.append("features:")
    for k, n in feat.most_common():
        lines.append(f"  {k:12s} {n}")
    bad = [k for k, v in tags.items() if v.get("very_bad") == "yes"]
    if bad:
        lines += ["", f"very-bad events ({len(bad)}):"] + [f"  {z}" for z in sorted(bad)]
    return "<pre>" + "\n".join(lines) + "</pre>"


def prerender(cls_name):
    df = load_events()
    sub = in_class(df, match_class(cls_name, df))
    for k, (_, r) in enumerate(sub.iterrows(), 1):
        try:
            _render_row(r)
            print(f"[{k}/{len(sub)}] {r['ZTFID']}")
        except Exception as e:
            print(f"[{k}/{len(sub)}] {r['ZTFID']} FAILED: {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Light-curve morphology review (web app).")
    ap.add_argument("--prerender", action="store_true",
                    help="draw the light-curve cards now instead of on first view")
    ap.add_argument("--cls", default="all", help="with --prerender: one class, e.g. Ibn")
    a = ap.parse_args()
    if a.prerender:
        prerender(a.cls)
    else:
        print(f"morphology review -> http://localhost:{PORT}   (summary at /summary)")
        print(f"tags    : {OUT}\nremarks : {REVIEW}\ncards   : {PNG_CACHE}")
        app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)