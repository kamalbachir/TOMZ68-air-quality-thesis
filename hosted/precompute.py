"""Run locally before every deployment:  python hosted/precompute.py   (set OPENAQ_API_KEY to include the newest days)
Writes   data/presets.json            the peak days shown as cards
         data/replay/<hour>.json      full answer of each peak day (all three models, trained only on data before that hour)
         models/live_models.joblib    the three models trained on all data so far, used by the hosted Forecast
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.environ.setdefault("AIRQ_CACHE", "/tmp/airq_precompute")
if not os.path.isdir(os.environ["AIRQ_CACHE"]):
    import shutil; shutil.copytree(os.path.join(ROOT, "live", "cache"), os.environ["AIRQ_CACHE"])
sys.path.insert(0, os.path.join(ROOT, "live")); sys.path.insert(0, os.path.join(ROOT, "live", "app"))
import server as S, joblib
os.makedirs(os.path.join(ROOT, "data", "replay"), exist_ok=True); os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
S.refresh_base(True)
pres = S.presets()
json.dump(pres, open(os.path.join(ROOT, "data", "presets.json"), "w"))
for p in pres:
    d = S.predict("replay", p["time"]); t = p["time"]
    name = t.replace("-", "").replace(":", "").replace("T", "T")[:11]            # 2026-09-02T00:00 -> 20260902T00
    json.dump(d, open(os.path.join(ROOT, "data", "replay", name + ".json"), "w")); print("replay", p["time"], d["now"]["pm25"], flush=True)
g, t_now, note, source = S.live_frame()
models = S.fit(g, None, "live-final")
joblib.dump({"trained_until": t_now.strftime("%d %b %Y %H:%M") + " Riyadh time", **{k: models[k] for k in S.MODEL_NAMES}},
            os.path.join(ROOT, "models", "live_models.joblib"), compress=3)
print("live models trained until", t_now, "| source:", source)
