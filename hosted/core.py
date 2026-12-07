"""Logic of the hosted (Vercel) version. It reuses live/app/server.py, so the numbers are the same as in the local application.

Differences to the local server, because a Vercel function has 1 CPU, 300 s per request and a read-only disk:
  * the six peak days are pre-computed (data/replay/*.json, all three models trained only on data before each hour)
  * the Forecast uses models trained ahead of time (models/live_models.joblib); the page shows the training date
  * a custom past date trains Linear Regression and XGBoost on demand; the Random Forest is not available for it
"""
import os, sys, json, shutil, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("AIRQ_CACHE", "/tmp/airq_cache")                       # the project folder is read-only on Vercel
_src, _dst = os.path.join(ROOT, "live", "cache"), os.environ["AIRQ_CACHE"]
if _dst != _src and not os.path.isdir(_dst) and os.path.isdir(_src): shutil.copytree(_src, _dst)
sys.path.insert(0, os.path.join(ROOT, "live")); sys.path.insert(0, os.path.join(ROOT, "live", "app"))
import pandas as pd
import server as S
import joblib

DATA, MODELS = os.path.join(ROOT, "data"), os.path.join(ROOT, "models")
_live, _memo, _custom = None, {}, {}


def _live_models():
    global _live
    if _live is None: _live = joblib.load(os.path.join(MODELS, "live_models.joblib"))
    return _live


def presets_payload():
    S.refresh_base()
    pres = json.load(open(os.path.join(DATA, "presets.json")))
    return {"presets": pres, "data_from": S.BASE.index.min().isoformat(), "data_to": S.BASE["pm25"].dropna().index.max().isoformat(),
            "replay_from": (S.BASE["pm25"].dropna().index[0] + pd.Timedelta(days=30)).isoformat()}


def _fit_some(g, until, keys):
    out = {k: {} for k in keys}
    for h in S.HS:
        X, y = S.A.origin_features(g, h)
        ok = X.notna().all(axis=1) & y.notna() & ((X.index + pd.Timedelta(hours=h)) < until)
        for k in keys: out[k][h] = S.make_model(k).fit(X[ok], y[ok])
    return out


def predict(mode, when):
    S.refresh_base()
    if mode == "replay":
        t_now, err = S.replay_hour(when)
        if err: return {"error": err}
        f = os.path.join(DATA, "replay", f"{t_now:%Y%m%dT%H}.json")
        if os.path.exists(f): return json.load(open(f))                      # pre-computed peak day: all three models
        key = f"{t_now:%Y%m%d%H}"
        if key not in _custom:
            if len(_custom) > 3: _custom.pop(next(iter(_custom)))
            _custom[key] = _fit_some(S.BASE, t_now + pd.Timedelta(hours=1), ("lr", "xgb"))
        return S.respond(S.BASE, t_now, _custom[key], "replay")
    g, t_now, note, source = S.live_frame()
    lm = _live_models(); key = f"{t_now:%Y%m%d%H}"
    if key in _memo: return _memo[key]
    res = S.respond(g, t_now, {k: lm[k] for k in S.MODEL_NAMES}, "live", note, source)
    res["trained_until"] = lm["trained_until"]
    res["note"] = (res["note"] + " " if res["note"] else "") + f"Models were trained ahead of time on data up to {lm['trained_until']}."
    _memo.clear(); _memo[key] = res
    return res
