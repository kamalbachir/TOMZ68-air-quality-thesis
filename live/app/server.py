"""
Air-quality application (thesis demo): press a button, get the EPA class, the early alert and a short-term PM2.5 forecast.

Run:   ~/.venvs/thesis/bin/python live/app/server.py      then open  http://localhost:8765
Live data:   set OPENAQ_API_KEY first (free key from explore.openaq.org). Without it the page uses the newest archived data
             and says clearly how old it is.
Replay mode: pick any past hour; the models are trained only on data BEFORE that hour, then the forecast is drawn
             next to what really happened.
Only the Python standard library is used for the server.
"""
import glob, json, os, sys, threading, traceback, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import airq_live as A

TZ = "Asia/Riyadh"
HS = list(range(1, 25))
_lock = threading.Lock()


def load_base():
    files = sorted(glob.glob(os.path.join(A.CACHE, "location-3185012-2026*.csv.gz")))
    parts = [A.load_history()] + ([A.to_wide(pd.concat([pd.read_csv(f) for f in files]))] if files else [])
    return A.regular(pd.concat(parts).groupby(level=0).last())


BASE = load_base()
_last_refresh = 0.0


def refresh_base(force=False):
    """add the newest days to BASE: public archive (a few days behind) and, with an API key, the last 7 days from the live API."""
    global BASE, _last_refresh
    import time
    if not force and time.time() - _last_refresh < 900: return
    _last_refresh = time.time()
    parts = [BASE]
    try: parts.append(A.fetch_archive(14))
    except BaseException: pass
    if os.environ.get("OPENAQ_API_KEY"):
        try: parts.append(A.fetch_api(168))
        except BaseException: pass
    if len(parts) > 1: BASE = A.regular(pd.concat(parts).groupby(level=0).last())
_models = {}


# The three models of the thesis, all trained on the same 23 features (A.origin_features), one model per forecast distance.
# Settings are the tuned ones from the notebook: XGBoost (150 trees, depth 2, lr 0.03, L1/L2 penalties) and the regularized
# Random Forest (300 trees, depth 6, min leaf 8, sqrt features).
MODEL_NAMES = A.MODEL_NAMES
make_model = A.make_model


def fit(g, until, key):
    """all three models, one per forecast distance (1..24 h), trained only on targets before `until`."""
    if key in _models: return _models[key]
    out = {k: {} for k in MODEL_NAMES}
    for h in HS:
        X, y = A.origin_features(g, h)
        ok = X.notna().all(axis=1) & y.notna()
        if until is not None: ok &= (X.index + pd.Timedelta(hours=h)) < until
        for k in MODEL_NAMES: out[k][h] = make_model(k).fit(X[ok], y[ok])
    if len(_models) > 9: _models.pop(next(iter(_models)))
    _models[key] = out
    return out


def presets():
    s = BASE["pm25"]; sf = s.interpolate(limit=3)
    pk, _ = find_peaks(sf.fillna(sf.mean()).values, prominence=23.3, distance=4)
    pk = [p for p in pk if not np.isnan(s.iloc[p]) and p >= 30]
    top = sorted(pk, key=lambda p: -s.iloc[p])[:7]
    nb = s.index.get_loc(pd.Timestamp("2025-12-04 08:00", tz=TZ))            # the peak used in the notebook backtest
    if nb not in top: top.append(nb)
    out = []
    for p in sorted(top, key=lambda p: s.index[p]):
        o = next((p - k for k in (3, 2, 4, 1) if not np.isnan(s.iloc[p - k])), None)   # hour 3 h before the top that has a reading
        if o is None: continue
        t0 = s.index[o]
        out.append({"time": t0.strftime("%Y-%m-%dT%H:%M"), "label": f"{s.index[p]:%d %b %Y}  -  peak of {s.iloc[p]:.0f} \u00b5g/m\u00b3", "lead": int(p - o), "date": f"{s.index[p]:%d %b %Y}", "peak": round(float(s.iloc[p]), 0), "peak_time": f"{s.index[p]:%H:%M}"})
    return out


def forecast_peak(fc, pm_now):
    """highest forecast hour, and whether the forecast curve has a real peak (scipy find_peaks, same rule as the notebook)."""
    if not fc: return None
    vals = np.array([pm_now] + [f["pm25"] for f in fc])
    top = max(fc, key=lambda f: f["pm25"])
    pk, _ = find_peaks(vals, prominence=10.0, distance=4)
    return {"max": top["pm25"], "h": top["h"], "time": top["time"], "class": top["class"],
            "has_peak": bool(len(pk)), "peak_hours": [int(i) for i in pk]}


def api_error(e):
    """short readable reason, e.g. 'HTTP 401 Unauthorized: invalid key'"""
    code = getattr(e, "code", None)
    if code is None: return type(e).__name__
    try: body = e.read().decode("utf-8", "ignore")[:120].replace("\n", " ")
    except Exception: body = ""
    return f"HTTP {code} {getattr(e, 'reason', '')}" + (f": {body}" if body else "")


def live_frame():
    """the newest data (archive, plus the live API when a key is set) and the newest usable hour."""
    note = ""
    g = BASE
    source = "archive"
    key = os.environ.get("OPENAQ_API_KEY")
    if key:
        try:
            g = A.regular(pd.concat([BASE, A.fetch_api(72)]).groupby(level=0).last()); source = "live API"
        except SystemExit as e:
            note = f"Live API unavailable ({e}); showing archived data."
        except Exception as e:
            note = f"Live API unavailable ({api_error(e)}); showing archived data."
    else:
        note = "Live API not configured: showing archived data (a few days old)."
        try:                                         # pick up any archive days published since the server started
            g = A.regular(pd.concat([BASE, A.fetch_archive(10)]).groupby(level=0).last())
        except BaseException:
            g = BASE
    Xl, _ = A.origin_features(g, 1)
    usable = Xl.index[Xl.notna().all(axis=1)]
    return g, usable[-1], note, source


def replay_hour(when):
    """validate the chosen hour; returns (t_now, error)."""
    t_now = pd.Timestamp(when).tz_localize(TZ) if pd.Timestamp(when).tzinfo is None else pd.Timestamp(when)
    t_now = t_now.floor("h")
    if t_now not in BASE.index or np.isnan(BASE["pm25"].get(t_now, np.nan)):
        return None, "The sensor has no reading at that hour. Pick another time."
    earliest = BASE["pm25"].dropna().index[0] + pd.Timedelta(days=30)
    if t_now < earliest:
        return None, f"Too early: the models need at least 30 days of earlier data. Choose a date after {earliest:%d %b %Y}."
    return t_now, None


def respond(g, t_now, models, mode, note="", source="replay"):
    """the full answer for one hour. `models` maps model key -> {horizon: fitted model}; a missing key means 'not available'."""
    s = g["pm25"]
    pm = float(s[t_now]); r2 = pm - float(s.get(t_now - pd.Timedelta(hours=2), np.nan))
    r2 = 0.0 if np.isnan(r2) else r2
    cls, status, msg = A.alert_level(pm, r2)
    mom = None                                          # "if the rise continues": a scenario from the rate of change, NOT a forecast
    slope = r2 / 2.0
    if cls != "UNSAFE" and slope >= 2.0:
        bound, nxt = A.NEXT[cls]; hrs = (bound - pm) / slope
        if 0 < hrs <= 12: mom = {"slope": round(slope, 1), "hours": round(hrs, 1), "boundary": bound, "to": nxt}
    age = float((pd.Timestamp.now(tz=TZ) - t_now) / pd.Timedelta(hours=1)) if mode == "live" else None
    forecasts, peaks = {}, {}
    feats = {h: A.origin_features(g, h)[0] for h in HS}
    for k in MODEL_NAMES:
        fc = []
        if k in models:
            for h in HS:
                X = feats[h]
                if t_now in X.index and X.loc[t_now].notna().all():
                    v = max(0.0, float(models[k][h].predict(X.loc[[t_now]])[0]))
                    fc.append({"h": h, "time": (t_now + pd.Timedelta(hours=h)).isoformat(), "pm25": round(v, 1), "class": A.category(v)})
        forecasts[k] = fc
        peaks[k] = forecast_peak(fc, pm)
    hist = s.loc[t_now - pd.Timedelta(hours=24): t_now]
    res = {"mode": mode, "note": note, "age_h": age, "source": (source if mode == "live" else "replay"), "momentum": mom,
           "now": {"time": t_now.isoformat(), "pm25": round(pm, 1), "change2h": round(r2, 1), "class": cls, "status": status, "message": msg},
           "forecasts": forecasts, "peaks": peaks, "models": MODEL_NAMES, "unavailable": [k for k in MODEL_NAMES if k not in models],
           "history": [{"t": t.isoformat(), "v": (None if np.isnan(v) else round(float(v), 1))} for t, v in hist.items()]}
    if mode == "replay":
        fut = s.loc[t_now + pd.Timedelta(hours=1): t_now + pd.Timedelta(hours=24)]
        res["future"] = [{"t": t.isoformat(), "v": (None if np.isnan(v) else round(float(v), 1))} for t, v in fut.items()]
        res["note"] = f"Replay: models trained only on data before {t_now:%d %b %Y %H:%M}. "
    return res


def predict(mode, when):
    if mode == "replay":
        t_now, err = replay_hour(when)
        if err: return {"error": err}
        models = fit(BASE, t_now + pd.Timedelta(hours=1), f"replay-{t_now:%Y%m%d%H}")
        return respond(BASE, t_now, models, "replay")
    g, t_now, note, source = live_frame()
    models = fit(g, None, f"live-{t_now:%Y%m%d%H}")
    return respond(g, t_now, models, "live", note, source)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                self.send(200, open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "public", "index.html"), "rb").read(), "text/html; charset=utf-8")
            elif u.path == "/api/presets":
                refresh_base()
                self.send(200, json.dumps({"presets": presets(), "data_from": BASE.index.min().isoformat(), "data_to": BASE["pm25"].dropna().index.max().isoformat(), "replay_from": (BASE["pm25"].dropna().index[0] + pd.Timedelta(days=30)).isoformat()}))
            elif u.path == "/api/predict":
                with _lock:
                    out = predict(q.get("mode", ["live"])[0], q.get("time", [""])[0])
                self.send(200, json.dumps(out))
            else:
                self.send(404, "not found", "text/plain")
        except Exception as e:
            traceback.print_exc(); self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))


if __name__ == "__main__":
    def _warm():                                         # pre-train the listed days so they open quickly
        import time; time.sleep(1)
        refresh_base(True)
        try:
            with _lock: predict("live", "")
        except BaseException: pass
        for pr in presets():
            try:
                with _lock: predict("replay", pr["time"])
            except BaseException: pass
    threading.Thread(target=_warm, daemon=True).start()
    port = int(os.environ.get("PORT", "8765"))
    print(f"Air quality app on http://localhost:{port}  (data up to {BASE['pm25'].dropna().index.max()})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
