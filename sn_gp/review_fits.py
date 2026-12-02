"""
review_fits.py  --  review the GP fits event by event.

    python review_fits.py          ->  http://127.0.0.1:5002
    (from your laptop:  ssh -L 5002:localhost:5002 ariywagh@prospero...)

Events     : every row of BTS_SESN.csv that has photometry, EXCEPT type 'SN IIb'.
             Shown as  IAUID (ZTFID).
Tabs       : the four kernels, each with its BIC; star = lowest BIC.
Per kernel : verdict good / bad / keep + remark      -> fit/fit_review.csv
Per event  : REJECT (top bar)                        -> fit/rejected_events.csv
             Rejected events are never measured or analysed
             (measure_population.py skips them).
Reads fits from config.JSON_DIR and plots from config.FIG_DIR.
"""

import os
import json
import pandas as pd
from flask import (Flask, request, redirect, url_for, send_file,
                   render_template_string, abort)

import config

BTS_LIST = os.path.expanduser("~/GP_SN/BTS_SESN.csv")     # same catalogue batch_fit.py uses
EXCLUDE_TYPES = {"SN IIb"}                                 # never reviewed or analysed
FIGS = config.FIG_DIR
JSONS = config.JSON_DIR
REVIEW = os.path.join(config.FIT_ROOT, "fit_review.csv")
REJECTED = os.path.join(config.FIT_ROOT, "rejected_events.csv")
KERNELS = ["gibbs", "changepoint", "changepoint_1", "matern32"]
GKEYS = [f"{k}_constant" for k in KERNELS]

app = Flask(__name__)


# ---------------------------------------------------------------- events
_EV = {"mtime": None, "list": []}

def events():
    """[(ZTFID, IAUID, type)], sorted by ZTFID: catalogue rows with photometry,
       minus the excluded types."""
    mt = os.path.getmtime(BTS_LIST)
    if _EV["mtime"] != mt:
        b = pd.read_csv(BTS_LIST, dtype=str).fillna("")
        out = []
        for _, r in b.iterrows():
            z, t = r.get("ZTFID", "").strip(), r.get("type", "").strip()
            if not z or t in EXCLUDE_TYPES:
                continue
            if not os.path.exists(os.path.join(config.CSV_DIR, f"{z}.csv")):
                continue
            iau = r.get("IAUID", "").strip()
            out.append((z, "" if iau in ("", "-", "nan", "None") else iau, t))
        _EV.update(mtime=mt, list=sorted(set(out)))
    return _EV["list"]

def display_name(z, iau):
    return f"{iau} ({z})" if iau else z


# ---------------------------------------------------------------- fits
def fit_info(z):
    """{kernel: metrics} read straight from the fit JSONs, plus the lowest-BIC kernel."""
    info = {}
    for k in KERNELS:
        p = os.path.join(JSONS, f"{z}_{k}_constant.json")
        if os.path.exists(p):
            try:
                r = json.load(open(p))
                info[k] = dict(BIC=float(r["BIC"]), AIC=float(r["AIC"]), k=int(r["k"]),
                               left=r.get("left"), right=r.get("right"))
            except Exception:
                pass
    best = min(info, key=lambda k: info[k]["BIC"]) if info else None
    return info, best

def window_text(m):
    l, r = m.get("left"), m.get("right")
    if l is None and r is None:
        return "fit window: whole light curve"
    lo = f"{-float(l):+.0f} d" if l is not None else "start"
    hi = f"{float(r):+.0f} d" if r is not None else "end"
    return f"fit window: {lo} to {hi}"


# ---------------------------------------------------------------- review files
def load_review():
    """(group, ZTFID) -> (remark, verdict)"""
    if not os.path.exists(REVIEW):
        return {}
    d = pd.read_csv(REVIEW, dtype=str).fillna("")
    return {(r["group"], r["ZTFID"]): (r.get("remark", ""), r.get("verdict", ""))
            for _, r in d.iterrows()}

def save_review(group, z, remark, verdict):
    rows = load_review()
    if not remark and not verdict and (group, z) not in rows:
        return                                     # nothing to record
    rows[(group, z)] = (remark, verdict)
    out = [dict(group=g, ZTFID=zz, remark=rm, verdict=vd)
           for (g, zz), (rm, vd) in sorted(rows.items())]
    pd.DataFrame(out, columns=["group", "ZTFID", "remark", "verdict"]).to_csv(REVIEW, index=False)

def load_rejected():
    """ZTFID -> IAUID"""
    if not os.path.exists(REJECTED):
        return {}
    d = pd.read_csv(REJECTED, dtype=str).fillna("")
    return dict(zip(d["ZTFID"], d["IAUID"]))

def toggle_rejected(z, iau):
    rej = load_rejected()
    if z in rej:
        rej.pop(z)
    else:
        rej[z] = iau
    pd.DataFrame(sorted(rej.items()), columns=["ZTFID", "IAUID"]).to_csv(REJECTED, index=False)


# ---------------------------------------------------------------- routes
@app.route("/")
def index():
    return redirect(url_for("view", gkey=GKEYS[0], i=0))

@app.route("/group/<gkey>/event/<int:i>")
def view(gkey, i):
    if gkey not in GKEYS:
        abort(404)
    ev = events()
    if not ev:
        return f"no events found -- check {BTS_LIST} and {config.CSV_DIR}"
    i = max(0, min(i, len(ev) - 1))
    z, iau, sn_type = ev[i]
    kern = gkey.replace("_constant", "")
    info, best = fit_info(z)
    review = load_review()
    remark, verdict = review.get((gkey, z), ("", ""))
    rejected = load_rejected()

    tabs = [dict(key=f"{k}_constant", label=k,
                 bic=(f"BIC {info[k]['BIC']:.0f}" if k in info else "no fit"),
                 best=(k == best),
                 verdict=review.get((f"{k}_constant", z), ("", ""))[1])
            for k in KERNELS]
    m = info.get(kern)
    stats = (f"AIC={m['AIC']:.1f}   BIC={m['BIC']:.1f}   k={m['k']}   |   {window_text(m)}"
             if m else "")
    png = f"{z}_{kern}_constant.png"
    ev_ids = {e[0] for e in ev}
    n_reviewed = len({zz for (_, zz), (_, vd) in review.items() if vd} & ev_ids)

    return render_template_string(
        TEMPLATE, gkey=gkey, idx=i, total=len(ev), tabs=tabs,
        prev_i=max(0, i - 1), next_i=min(len(ev) - 1, i + 1),
        z=z, iau=iau, name=display_name(z, iau), sn_type=sn_type,
        png=png, has_png=os.path.exists(os.path.join(FIGS, png)),
        stats=stats, is_best=(kern == best), remark=remark, verdict=verdict,
        is_rejected=(z in rejected), n_rejected=len(set(rejected) & ev_ids),
        n_reviewed=n_reviewed)

@app.route("/plot/<fname>")
def plot(fname):
    p = os.path.join(FIGS, fname)
    if not os.path.exists(p):
        abort(404)
    return send_file(p, mimetype="image/png")

@app.route("/save", methods=["POST"])
def save():
    cur, z = request.form["cur_gkey"], request.form["zid"]
    nav = request.form.get("nav", f"{cur}:0")
    save_review(cur, z, request.form.get("remark", "").strip(), request.form.get("verdict", ""))
    if nav.startswith("REJECT:"):                          # toggle, stay on this event
        _, gk, i = nav.split(":")
        toggle_rejected(z, request.form.get("iau", ""))
        return redirect(url_for("view", gkey=gk, i=int(i)))
    gk, i = nav.split(":")
    return redirect(url_for("view", gkey=gk, i=int(i)))

@app.route("/goto")
def goto():
    """Search by IAUID or ZTFID (any part of it, case and spaces ignored)."""
    gkey = request.args.get("gkey", GKEYS[0])
    q = request.args.get("q", "").strip().lower().replace(" ", "")
    target = 0
    for j, (z, iau, _) in enumerate(events()):
        if q and (q in z.lower() or q in iau.lower().replace(" ", "")):
            target = j
            break
    return redirect(url_for("view", gkey=gkey, i=target))

@app.route("/jump")
def jump():
    gkey = request.args.get("gkey", GKEYS[0])
    try:
        num = int(request.args.get("n", "1"))
    except ValueError:
        num = 1
    return redirect(url_for("view", gkey=gkey, i=max(0, num - 1)))


TEMPLATE = """
<!doctype html><html><head><meta charset="utf-8"><title>{{name}} - fit review</title>
<style>
 body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f4f6;color:#222;}
 .bar{position:sticky;top:0;z-index:50;background:#fff;border-bottom:1px solid #ccc;
      padding:8px 14px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;
      box-shadow:0 1px 5px rgba(0,0,0,.08);}
 .bar2{position:static;box-shadow:none;}
 .sp{flex:1;} .info{font-size:13px;color:#555;}
 button{cursor:pointer;padding:5px 10px;border:1px solid #bbb;background:#fafafa;
        border-radius:4px;font-size:12px;color:#222;}
 button.cur{background:#2d6cdf;color:#fff;border-color:#2d6cdf;font-weight:bold;}
 button.save{background:#1a9c4c;color:#fff;border-color:#1a9c4c;font-weight:bold;}
 button.rej{background:#c62828;color:#fff;border-color:#c62828;font-weight:bold;}
 button.unrej{background:#fff;color:#c62828;border:2px solid #c62828;font-weight:bold;}
 .tag{font-size:11px;padding:0 5px;border-radius:6px;margin-left:3px;background:#e7f6ec;color:#1a7a40;}
 .tag.bad{background:#fde8e8;color:#b00;} .tag.keep{background:#fff4d6;color:#8a6d00;}
 input.q{padding:5px;border:1px solid #bbb;border-radius:4px;font-size:12px;width:150px;}
 .item{background:#fff;margin:14px auto;padding:12px 16px;max-width:1100px;
       border:1px solid #ddd;border-radius:6px;}
 .item h3{margin:0 0 4px;font-size:18px;}
 .item h3 .zid{font-family:monospace;font-size:14px;color:#666;font-weight:normal;}
 .mx{font-size:13px;color:#444;margin-bottom:8px;font-family:monospace;}
 .banner{background:#c62828;color:#fff;padding:8px 12px;border-radius:5px;margin:6px 0;font-weight:bold;}
 .item img{display:block;width:100%;max-width:1040px;height:auto;border:1px solid #eee;}
 .miss{color:#b00;font-size:14px;padding:30px;border:1px dashed #b00;}
 .remark{width:100%;margin-top:10px;padding:8px;border:1px solid #bbb;border-radius:4px;
         font-size:14px;box-sizing:border-box;}
 .verdict{display:flex;gap:10px;margin:6px 0 12px;}
 .verdict label{font-size:18px;padding:10px 20px;border:2px solid #bbb;border-radius:8px;
                cursor:pointer;user-select:none;background:#fafafa;text-transform:capitalize;}
 .verdict label:hover{background:#eef;}
 .verdict input{transform:scale(1.4);margin-right:8px;vertical-align:middle;}
</style></head><body>
<form method="post" action="/save">
<input type="hidden" name="cur_gkey" value="{{gkey}}">
<input type="hidden" name="zid" value="{{z}}">
<input type="hidden" name="iau" value="{{iau}}">

<div class="bar">
  {% for t in tabs %}
    <button type="submit" name="nav" value="{{t.key}}:{{idx}}" class="{{ 'cur' if t.key==gkey else '' }}">
      {{t.label}} &middot; {{t.bic}}{% if t.best %} &#9733;{% endif %}
      {% if t.verdict %}<span class="tag {{t.verdict}}">{{t.verdict}}</span>{% endif %}
    </button>
  {% endfor %}
  <span class="sp"></span>
  {% if is_rejected %}
    <button type="submit" name="nav" value="REJECT:{{gkey}}:{{idx}}" class="unrej">&#8634; Un-reject event</button>
  {% else %}
    <button type="submit" name="nav" value="REJECT:{{gkey}}:{{idx}}" class="rej">&#10006; Reject event</button>
  {% endif %}
</div>

<div class="bar bar2">
  <span class="info">event {{idx+1}} / {{total}} &nbsp;&middot;&nbsp; reviewed {{n_reviewed}}
        &nbsp;&middot;&nbsp; rejected {{n_rejected}}</span>
  <button type="submit" name="nav" value="{{gkey}}:{{prev_i}}">&#9664; Back</button>
  <button type="submit" name="nav" value="{{gkey}}:{{next_i}}">Next &#9654;</button>
  <button type="submit" name="nav" value="{{gkey}}:{{idx}}" class="save">Save</button>
  <span class="sp"></span>
  <input class="q" form="searchform" name="q" placeholder="IAU name or ZTFID">
  <button form="searchform" type="submit">Go</button>
  &nbsp; go to #<input class="q" style="width:70px" form="jumpform" name="n" type="number" min="1">
  <button form="jumpform" type="submit">Go</button>
</div>

<div class="item">
  <h3>#{{idx+1}} &middot; {{iau or z}} {% if iau %}<span class="zid">({{z}})</span>{% endif %}
      &middot; <span style="color:#2d6cdf">{{sn_type}}</span>
      {% if is_best %}<span style="color:#1a9c4c;font-size:14px"> &mdash; lowest BIC</span>{% endif %}</h3>
  {% if is_rejected %}<div class="banner">REJECTED &mdash; this event is excluded from all analysis</div>{% endif %}
  <div class="mx">{{stats}}</div>

  <div class="verdict">
    {% for opt in ["good","bad","keep"] %}
      <label><input type="radio" name="verdict" value="{{opt}}" {{ 'checked' if verdict==opt else '' }}> {{opt}}</label>
    {% endfor %}
  </div>

  {% if has_png %}
    <img src="/plot/{{png}}" alt="{{name}}">
  {% else %}
    <div class="miss">no fit plot for this kernel (fit failed or not run): {{png}}</div>
  {% endif %}

  <input class="remark" type="text" name="remark" placeholder="remarks..." value="{{remark}}">
</div>
</form>

<form id="searchform" method="get" action="/goto"><input type="hidden" name="gkey" value="{{gkey}}"></form>
<form id="jumpform" method="get" action="/jump"><input type="hidden" name="gkey" value="{{gkey}}"></form>
</body></html>
"""


if __name__ == "__main__":
    ev = events()
    cat = pd.read_csv(BTS_LIST, dtype=str).fillna("")
    n_excl = int(cat["type"].str.strip().isin(EXCLUDE_TYPES).sum())
    print(f"{len(ev)} events to review  ({n_excl} of type {sorted(EXCLUDE_TYPES)} excluded; "
          f"catalogue {BTS_LIST})")
    print(f"plots   : {FIGS}\nfits    : {JSONS}\nreview  : {REVIEW}\nrejected: {REJECTED}")
    if not os.path.isdir(FIGS) or not any(f.endswith(".png") for f in os.listdir(FIGS)):
        print(f"WARNING: no PNGs in {FIGS} -- check which fig_* folder the batch wrote to")
    app.run(host="127.0.0.1", port=5002, debug=False)