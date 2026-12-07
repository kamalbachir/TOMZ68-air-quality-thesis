"""Entry point of the hosted version (Vercel). A plain WSGI app: /api/presets and /api/predict, everything else is the static page."""
import os, sys, json, traceback
from urllib.parse import parse_qs
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "hosted"))


def _send(start_response, code, body, ctype="application/json"):
    data = body if isinstance(body, bytes) else body.encode()
    start_response(f"{code} OK" if code == 200 else f"{code} ERROR", [("Content-Type", ctype), ("Content-Length", str(len(data))), ("Cache-Control", "no-store")])
    return [data]


def app(environ, start_response):
    path = environ.get("PATH_INFO", "/")
    try:
        if path in ("/", "/index.html"):
            return _send(start_response, 200, open(os.path.join(ROOT, "public", "index.html"), "rb").read(), "text/html; charset=utf-8")
        import core
        if path == "/api/presets":
            return _send(start_response, 200, json.dumps(core.presets_payload()))
        if path == "/api/predict":
            q = parse_qs(environ.get("QUERY_STRING", ""))
            return _send(start_response, 200, json.dumps(core.predict(q.get("mode", ["live"])[0], q.get("time", [""])[0])))
        return _send(start_response, 404, "not found", "text/plain")
    except Exception as e:
        traceback.print_exc()
        return _send(start_response, 500, json.dumps({"error": f"{type(e).__name__}: {e}"}))
