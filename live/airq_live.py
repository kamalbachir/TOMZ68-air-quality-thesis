"""
Live PM2.5 forecaster for the Riyadh sensor used in the thesis (OpenAQ location 3185012).

What it does
  1. Gets the newest hourly readings of the sensor (live OpenAQ API, or the public OpenAQ archive).
  2. Trains one Linear Regression per forecast distance (1, 3, 6, 12, 24 hours ahead) on the thesis data.
  3. Predicts PM2.5 at each distance from the newest hour and labels it SAFE / CAUTION / UNSAFE (EPA).

Usage (run inside the Thesis folder)
  python live/airq_live.py now                 # forecast from the newest data
  python live/airq_live.py now --source api    # use the live API (needs the OPENAQ_API_KEY environment variable)
  python live/airq_live.py evaluate            # accuracy of every forecast distance on the thesis test window
  python live/airq_live.py recent              # check against the newest days the model never saw
  python live/airq_live.py alert               # EPA class + early alert (approaching / rising toward the next class)
  python live/airq_live.py alert-backtest      # how early the alert would have warned before every unsafe episode

Inputs known at the forecast hour t: the 5 sensor variables (pm25, pm1, um003, humidity, temperature),
their value 1 hour ago, the mean of the last 3 and 7 hours, the value at the same hour yesterday as the target
hour, and the calendar (hour and month) of the target hour. Target: PM2.5 at t + h.
"""
import argparse, glob, gzip, io, json, os, sys, urllib.request, urllib.error
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.signal import find_peaks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST = os.path.join(ROOT, "DataSets", "Riyadh_OpenAQ_2024_2025_Combined.csv")
CACHE = os.environ.get("AIRQ_CACHE") or os.path.join(ROOT, "live", "cache")   # AIRQ_CACHE lets a read-only host (Vercel) use /tmp
def _load_env():
    """read live/.env (KEY=value lines) so the API key does not have to be exported by hand"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path): return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
LOCATION_ID = 3185012
SENSORS = {"pm1": 11083974, "pm25": 11083984, "relativehumidity": 11083982, "temperature": 11083979, "um003": 11083985}
VARS = list(SENSORS)
HORIZONS = [1, 3, 6, 12, 24]
TEST_START = pd.Timestamp("2025-11-24 05:00:00+03:00")   # first hour of the thesis test window


# ----------------------------------------------------------------------------- EPA classes (same limits as the notebook)
def category(pm25):
    if pm25 <= 35.4: return "SAFE"
    if pm25 <= 125.4: return "CAUTION"
    return "UNSAFE"


# ----------------------------------------------------------------------------- data in
def to_wide(long):
    """long table (datetime, parameter, value) -> one row per hour, one column per variable."""
    long = long.copy()
    long["datetime"] = pd.to_datetime(long["datetime"], utc=True).dt.tz_convert("Asia/Riyadh")
    w = long.pivot_table(index="datetime", columns="parameter", values="value", aggfunc="mean").sort_index()
    return w[[c for c in VARS if c in w.columns]]


def load_history():
    return to_wide(pd.read_csv(HIST))


def fetch_archive(days_back=10, end=None):
    """Public OpenAQ archive (no key needed, about 3-4 days behind real time). Files are cached in live/cache."""
    os.makedirs(CACHE, exist_ok=True)
    end = pd.Timestamp(end) if end is not None else pd.Timestamp.now(tz="Asia/Riyadh").normalize()
    frames = []
    for k in range(days_back + 8):                      # look back a bit further, the newest days are not published yet
        d = (end - pd.Timedelta(days=k))
        name = f"location-{LOCATION_ID}-{d:%Y%m%d}.csv.gz"
        path = os.path.join(CACHE, name)
        if not os.path.exists(path):
            url = (f"https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={LOCATION_ID}/"
                   f"year={d:%Y}/month={d:%m}/{name}")
            try:
                with urllib.request.urlopen(url, timeout=30) as r, open(path, "wb") as f:
                    f.write(r.read())
            except urllib.error.HTTPError:
                continue                                  # day not published (yet)
        frames.append(pd.read_csv(path))
        if len(frames) >= days_back: break
    if not frames: sys.exit("No archive files found.")
    return to_wide(pd.concat(frames))


def clean_key(k):
    """tolerate a key pasted with quotes, spaces, a line break or the 'OPENAQ_API_KEY=' prefix"""
    k = (k or "").strip().strip("\"'").strip()
    if k.upper().startswith("OPENAQ_API_KEY="): k = k.split("=", 1)[1].strip().strip("\"'").strip()
    return "".join(k.split())


def fetch_api(hours_back=72):
    """Live OpenAQ v3 API. Needs a free key in the OPENAQ_API_KEY environment variable."""
    key = clean_key(os.environ.get("OPENAQ_API_KEY"))
    if not key: sys.exit("Set OPENAQ_API_KEY first (free key from https://explore.openaq.org/register).")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    start = now - pd.Timedelta(hours=hours_back)
    rows = []
    for name, sid in SENSORS.items():
        page = 1
        while True:
            url = (f"https://api.openaq.org/v3/sensors/{sid}/measurements?datetime_from={start:%Y-%m-%dT%H:%M:%SZ}"
                   f"&datetime_to={now:%Y-%m-%dT%H:%M:%SZ}&limit=1000&page={page}")
            req = urllib.request.Request(url, headers={"X-API-Key": key})
            with urllib.request.urlopen(req, timeout=30) as r:
                res = json.load(r).get("results", [])
            for x in res:
                # The archive labels each hour by the END of the period (checked: API datetimeFrom + 1 h matches the archive exactly).
                rows.append({"datetime": x["period"]["datetimeTo"]["utc"], "parameter": name, "value": x["value"]})
            if len(res) < 1000: break
            page += 1
    if not rows: sys.exit("The API returned no data for the last %d hours." % hours_back)
    return to_wide(pd.DataFrame(rows))


# ----------------------------------------------------------------------------- features
def regular(w):
    """complete hourly grid, gaps stay NaN (so a 'lag of 24' always means exactly 24 hours)."""
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="h"))


def origin_features(g, h):
    """Features for every origin hour t on the grid g, for forecast distance h. Target = pm25 at t + h."""
    X = pd.DataFrame(index=g.index)
    for v in VARS:
        X[f"{v}_now"] = g[v]
        X[f"{v}_lag1"] = g[v].shift(1)
        X[f"{v}_roll3"] = g[v].rolling(3, min_periods=3).mean()
        X[f"{v}_roll7"] = g[v].rolling(7, min_periods=7).mean()
    X["pm25_target_yesterday"] = g["pm25"].shift(24 - h)         # same hour as the target, one day earlier (known at t)
    tt = g.index + pd.Timedelta(hours=h)                          # calendar of the target hour
    X["hour_sin"] = np.sin(2 * np.pi * tt.hour / 24); X["hour_cos"] = np.cos(2 * np.pi * tt.hour / 24)
    X["month_sin"] = np.sin(2 * np.pi * tt.month / 12); X["month_cos"] = np.cos(2 * np.pi * tt.month / 12)
    y = g["pm25"].shift(-h)
    return X, y


# The three models offered by the web application. All use the same 23 features (origin_features), one model per forecast distance.
# Settings are the tuned ones from the model-comparison sections of the notebook.
MODEL_NAMES = {"lr": "Linear Regression", "xgb": "Tuned XGBoost", "rf": "Tuned Random Forest"}


def make_model(k):
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    if k == "lr": return LinearRegression()
    if k == "xgb":
        return XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=2, min_child_weight=5, subsample=0.7, colsample_bytree=0.7,
                            reg_alpha=0.5, reg_lambda=2.0, random_state=42, objective="reg:squarederror", n_jobs=4)
    return RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_split=15, min_samples_leaf=8, max_features="sqrt",
                                 random_state=42, n_jobs=-1)


def fit_models(g, until=None):
    models = {}
    for h in HORIZONS:
        X, y = origin_features(g, h)
        ok = X.notna().all(axis=1) & y.notna()
        if until is not None: ok &= (X.index + pd.Timedelta(hours=h)) < until
        models[h] = LinearRegression().fit(X[ok], y[ok])
    return models


# ----------------------------------------------------------------------------- peak matching (same rule as the notebook)
def peak_scores(actual, pred, prom, dist=4, tol=3):
    ai, _ = find_peaks(np.asarray(actual), prominence=prom, distance=dist)
    pi, _ = find_peaks(np.asarray(pred), prominence=prom, distance=dist)
    cand = sorted((abs(a - p), ia, ip) for ia, a in enumerate(ai) for ip, p in enumerate(pi) if abs(a - p) <= tol)
    ua, up = set(), set()
    for _, ia, ip in cand:
        if ia in ua or ip in up: continue
        ua.add(ia); up.add(ip)
    return len(ai), len(pi), (len(ua) / len(ai) if len(ai) else np.nan), (len(up) / len(pi) if len(pi) else np.nan)


def score(g, models, mask_fn, label):
    """accuracy of every forecast distance on the origins selected by mask_fn(target_time)."""
    rows = []
    prom = max(10.0, g["pm25"].diff().std() * 3)
    for h in HORIZONS:
        X, y = origin_features(g, h)
        tgt = X.index + pd.Timedelta(hours=h)
        ok = X.notna().all(axis=1) & y.notna() & mask_fn(tgt)
        if ok.sum() < 30: continue
        p = pd.Series(models[h].predict(X[ok]), index=tgt[ok]); a = pd.Series(y[ok].values, index=tgt[ok])
        naive = g["pm25"][ok]
        cat_a = a.map(category); cat_p = p.map(category)
        na, npd, rec, prec = peak_scores(a.values, p.values, prom)
        _, _, rec_n, prec_n = peak_scores(a.values, naive.values, prom)      # naive = repeat the value at the forecast hour
        rows.append({"hours ahead": h, "n": int(ok.sum()), "MAE": round(mean_absolute_error(a, p), 2),
                     "R2": round(r2_score(a, p), 3), "MAE naive": round(mean_absolute_error(a, naive.values), 2),
                     "class acc": f"{(cat_a == cat_p).mean():.1%}",
                     "missed warnings": f"{((cat_a != 'SAFE') & (cat_p == 'SAFE')).sum()}/{(cat_a != 'SAFE').sum()}",
                     "peak recall": f"{rec:.0%}" if rec == rec else "-", "peak prec.": f"{prec:.0%}" if prec == prec else "-",
                     "naive recall": f"{rec_n:.0%}" if rec_n == rec_n else "-", "naive prec.": f"{prec_n:.0%}" if prec_n == prec_n else "-"})
    print(f"\n{label}")
    print(pd.DataFrame(rows).to_string(index=False))


# ----------------------------------------------------------------------------- commands
def cmd_now(a):
    hist = regular(load_history())
    recent = fetch_api(a.hours) if a.source == "api" else fetch_archive(a.days)
    models = fit_models(hist)
    cur = regular(recent)
    Xl, _ = origin_features(cur, 1)
    usable = Xl.index[Xl.notna().all(axis=1)]                      # hours with every input available
    if len(usable) == 0: sys.exit("Not enough recent hours (need 24 h of data with no gaps).")
    last = usable[-1]
    print(f"Newest usable hour: {last}   PM2.5 now = {cur.loc[last, 'pm25']:.1f} ug/m3  ({category(cur.loc[last, 'pm25'])})")
    print("\nForecast from that hour:")
    print(f"{'ahead':>6} {'time (Riyadh)':>22} {'PM2.5':>7}  class")
    for h in HORIZONS:
        X, _ = origin_features(cur, h)
        p = float(models[h].predict(X.loc[[last]])[0])
        print(f"{h:>4} h {str(last + pd.Timedelta(hours=h)):>22} {p:7.1f}  {category(p)}")


def cmd_evaluate(a):
    g = regular(load_history())
    models = fit_models(g, until=TEST_START)
    score(g, models, lambda t: t >= TEST_START, f"Thesis test window ({TEST_START:%d %b %Y} to 31 Dec 2025), trained only before it")


def cmd_recent(a):
    hist = regular(load_history())
    models = fit_models(hist)
    cur = regular(fetch_archive(a.days))
    print(f"New data the model never saw: {cur.index.min()} to {cur.index.max()}  ({cur['pm25'].notna().sum()} hours)")
    score(cur, models, lambda t: np.ones(len(t), bool), "Forecasts made from every hour of the newest days, checked against what happened")



# ----------------------------------------------------------------------------- threshold alerts (rule based, EPA categories only)
# The class always comes from the EPA limits (SAFE <= 35.4 < CAUTION <= 125.4 < UNSAFE). The early alert is expressed as a
# share of the NEXT EPA boundary, so no number outside the EPA scale is needed:
#   "approaching": PM2.5 is at least APPROACH (70%) of the next boundary (SAFE -> 24.8 of 35.4, CAUTION -> 87.8 of 125.4)
#   "rising":      PM2.5 is at least 57% of the next boundary AND it grew by 23% of the boundary within 2 hours
APPROACH_DEFAULT, RISE_FROM_FRAC, RISE_BY_FRAC = 0.70, 0.57, 0.23
LIMIT = 35.4
NEXT = {"SAFE": (35.4, "CAUTION"), "CAUTION": (125.4, "UNSAFE")}


def alert_level(pm, rise2, approach=APPROACH_DEFAULT):
    cls = category(pm)
    if cls == "UNSAFE": return cls, "UNSAFE", "Highest EPA tier. Avoid outdoor exercise."
    bound, nxt = NEXT[cls]
    if pm >= approach * bound:
        return cls, f"{cls}, approaching {nxt}", f"PM2.5 is at {pm / bound:.0%} of the {nxt} limit ({bound}). Be ready to adjust training."
    if pm >= RISE_FROM_FRAC * bound and rise2 >= RISE_BY_FRAC * bound:
        return cls, f"{cls}, rising toward {nxt}", f"PM2.5 grew {rise2:.1f} in 2 hours and is at {pm / bound:.0%} of the {nxt} limit."
    return cls, cls, "No alert."


def cmd_alert(a):
    recent = fetch_api(a.hours) if a.source == "api" else fetch_archive(a.days)
    s = regular(recent)["pm25"]
    last = s.dropna().index[-1]
    pm = s[last]; rise2 = pm - s.get(last - pd.Timedelta(hours=2), np.nan)
    cls, status, msg = alert_level(pm, 0 if np.isnan(rise2) else rise2, a.approach)
    age = (pd.Timestamp.now(tz="Asia/Riyadh") - last) / pd.Timedelta(hours=1)
    print(f"{last}   PM2.5 = {pm:.1f} ug/m3   change in 2 h = {rise2:+.1f}   (reading is {age:.1f} h old)")
    if age > 3: print(f"WARNING: the newest reading is {age:.0f} hours old, so this status may be out of date" + (" (the public archive is always a few days behind, use --source api)." if a.source != "api" else " (the sensor or the feed may be offline)."))
    print(f"EPA class: {cls}\nStatus:    {status}\n{msg}")
    print("\nlast 12 hours:"); print(s.loc[:last].tail(12).round(1).to_string())


def cmd_alert_backtest(a):
    """How early does the rule warn before each episode above 35.4? (episode = run of hours above 35.4, gaps of 2 h merged)"""
    files = sorted(glob.glob(os.path.join(CACHE, "location-3185012-2026*.csv.gz")))
    until = getattr(a, "until", None)                     # optional last day (YYYYMMDD) so the numbers do not change when newer days are cached
    if until: files = [f for f in files if os.path.basename(f)[-15:-7] <= until]
    g = regular(pd.concat([load_history()] + ([to_wide(pd.concat([pd.read_csv(f) for f in files]))] if files else [])).groupby(level=0).last())
    s = g["pm25"]; idx = s.index; uns = (s > LIMIT).fillna(False).values; n = len(s)
    eps = []; i = 0
    while i < n:
        if uns[i]:
            last = i; j = i
            while j + 1 < n and (uns[j + 1] or (j + 2 < n and uns[j + 2])):
                j += 1
                if uns[j]: last = j
            eps.append((i, last)); i = last + 1
        else: i += 1
    top = [int(np.argmax(s.values[a_:b_ + 1])) + a_ for a_, b_ in eps]
    rise2 = (s - s.shift(2)); ap = a.approach * LIMIT
    rules = {f"waiting for the limit (>= {LIMIT})": (s >= LIMIT).values,
             f"approaching ({a.approach:.0%} of {LIMIT} = {ap:.1f})": (s >= ap).values,
             "approaching or rising": ((s >= ap) | ((s >= RISE_FROM_FRAC * LIMIT) & (rise2 >= RISE_BY_FRAC * LIMIT))).fillna(False).values}
    cut = pd.Timestamp("2026-01-01", tz="Asia/Riyadh")
    for label, sel in [("before 2026", lambda t: t < cut), ("2026 (not used to pick the level)", lambda t: t >= cut)]:
        rows = []
        for name, r in rules.items():
            lead_u, lead_t, pre, cnt = [], [], 0, 0
            for k, (a_, b_) in enumerate(eps):
                if not sel(idx[a_]): continue
                cnt += 1; lo = max(0, a_ - 12, eps[k - 1][1] + 1 if k else 0); hit = np.where(r[lo:a_ + 1])[0]
                if len(hit): t = lo + hit[0]; lead_u.append(a_ - t); lead_t.append(top[k] - t); pre += (a_ - t >= 1)
            on = np.where(r)[0]; runs = []
            for t in on:
                if not runs or t - runs[-1][1] > 3: runs.append([t, t])
                else: runs[-1][1] = t
            weeks = sum(1 for t in idx if sel(t)) / 168
            nc = sum(1 for a_, b_ in runs if sel(idx[a_]) and not uns[a_:b_ + 8].any())
            rows.append((name, cnt, f"{pre / cnt:.0%}", np.median(lead_u) if lead_u else np.nan, np.median(lead_t) if lead_t else np.nan, f"{nc / weeks:.1f}"))
        print(f"\nEpisodes above {LIMIT} {label}")
        print(pd.DataFrame(rows, columns=["rule", "episodes", "warned 1+ h before the limit", "median hours before the limit", "median hours before the top", "unconfirmed alerts / week"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("now"); n.add_argument("--source", choices=["archive", "api"], default="archive")
    n.add_argument("--days", type=int, default=10); n.add_argument("--hours", type=int, default=72)
    n.set_defaults(fn=cmd_now)
    e = sub.add_parser("evaluate"); e.set_defaults(fn=cmd_evaluate)
    al = sub.add_parser("alert"); al.add_argument("--source", choices=["archive", "api"], default="archive")
    al.add_argument("--days", type=int, default=3); al.add_argument("--hours", type=int, default=48)
    al.add_argument("--approach", type=float, default=APPROACH_DEFAULT); al.set_defaults(fn=cmd_alert)
    ab = sub.add_parser("alert-backtest"); ab.add_argument("--approach", type=float, default=APPROACH_DEFAULT); ab.set_defaults(fn=cmd_alert_backtest)
    r = sub.add_parser("recent"); r.add_argument("--days", type=int, default=10); r.set_defaults(fn=cmd_recent)
    args = ap.parse_args(); args.fn(args)
