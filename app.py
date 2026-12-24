"""برنامه‌ی تحلیل ریتم قلب: یک سرور محلی کوچک + صفحه‌ی index.html.

اجرا: دابل‌کلیک روی Start.bat (یا: python app.py). برنامه خودش مرورگر را باز می‌کند.
فقط روی همین کامپیوتر (127.0.0.1) در دسترس است و داده‌ی شما جایی ارسال نمی‌شود.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import tempfile
import threading
import traceback
import uuid
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib

import ecg_core

FROZEN = bool(getattr(sys, "frozen", False))                      # True وقتی برنامه به‌صورت .exe اجرا می‌شود
RES_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))   # index.html و مدل داخل بسته
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent   # کنار برنامه
HERE = RES_DIR


def default_model_path() -> Path:
    """اول کنار برنامه (می‌توانید مدل را عوض کنید)، بعد مدلی که داخل .exe بسته‌بندی شده."""
    for p in (os.environ.get("HEARTAPP_MODEL"), APP_DIR / "model.joblib", RES_DIR / "model.joblib"):
        if p and Path(p).exists():
            return Path(p)
    return APP_DIR / "model.joblib"


MODEL_PATH = default_model_path()
MAX_BODY = 200 * 1024 * 1024
CACHE: "OrderedDict[str, dict]" = OrderedDict()
BUNDLE = None
LOAD_ERROR = None


class UserError(Exception):
    """خطایی که پیامش برای کاربر نمایش داده می‌شود."""


def load_model():
    global BUNDLE, LOAD_ERROR
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(MODEL_PATH.name)
        b = joblib.load(MODEL_PATH)
        if b.get("kind") != "ecg":
            raise ValueError("this model file was not made by ecg-train")
        BUNDLE = b
        LOAD_ERROR = None
    except Exception as exc:  # نمایش در صفحه
        BUNDLE, LOAD_ERROR = None, f"{type(exc).__name__}: {exc}"


def status() -> dict:
    if BUNDLE is None:
        return {"model_loaded": False, "error": LOAD_ERROR, "model_file": MODEL_PATH.name}
    return {"model_loaded": True, "model": BUNDLE.get("model_name"), "threshold": round(float(BUNDLE["threshold"]), 3),
            "window_sec": BUNDLE["window_sec"], "model_file": MODEL_PATH.name}


def analyze(payload: dict) -> dict:
    if BUNDLE is None:
        raise UserError("فایل مدل پیدا نشد. فایل model.joblib را کنار app.py بگذارید.")
    files = payload.get("files") or []
    if not files:
        raise UserError("هیچ فایلی انتخاب نشده است.")
    names = {}
    for f in files:
        n = Path(str(f.get("name", ""))).name
        if n:
            names[n] = base64.b64decode(f.get("b64", ""))
    low = {n.lower(): n for n in names}
    heas = [n for n in low if n.endswith(".hea")]
    texts = [n for n in low if n.endswith((".csv", ".txt"))]

    truth_s = truth_y = None
    if heas:
        stem = heas[0][:-4]
        if stem + ".dat" not in low:
            raise UserError(f"برای رکورد «{stem}» فایل «{stem}.dat» هم لازم است. هر دو فایل (.hea و .dat) را انتخاب کنید.")
        has_atr = stem + ".atr" in low
        with tempfile.TemporaryDirectory() as tmp:
            for n in (stem + ".hea", stem + ".dat", stem + ".atr"):
                if n in low:
                    (Path(tmp) / n).write_bytes(names[low[n]])
            try:
                sig, fs, truth_s, truth_y = ecg_core.read_wfdb(str(Path(tmp) / stem), has_atr)
            except RuntimeError:
                raise
            except Exception as exc:
                raise UserError(f"خواندن رکورد ممکن نشد ({type(exc).__name__}). مطمئن شوید فایل‌های .hea و .dat مال یک رکورد هستند.")
        label = stem
    elif texts:
        fs = payload.get("fs")
        try:
            fs = float(fs)
        except (TypeError, ValueError):
            fs = 0.0
        if fs < 50 or fs > 2000:
            raise UserError("برای فایل CSV یا متنی، فرکانس نمونه‌برداری (تعداد نمونه در ثانیه، مثلاً ۳۶۰) را وارد کنید.")
        try:
            sig = ecg_core.read_text_signal(names[low[texts[0]]], int(payload.get("column") or 0))
        except ValueError as exc:
            raise UserError("در فایل عدد کافی پیدا نشد. هر خط باید یک نمونه‌ی ECG باشد." if "100 numeric" in str(exc) else str(exc))
        label = Path(texts[0]).stem
    else:
        raise UserError("فایل پشتیبانی‌شده پیدا نشد. فایل‌های .hea و .dat (رکورد PhysioNet) یا یک فایل .csv انتخاب کنید.")

    try:
        res = ecg_core.analyze_signal(BUNDLE, sig, fs, truth_s, truth_y)
    except ValueError as exc:
        raise UserError("سیگنال کوتاه‌تر از یک پنجره‌ی تحلیل است." if "shorter" in str(exc) else str(exc))
    rid = uuid.uuid4().hex[:10]
    CACHE[rid] = res
    while len(CACHE) > 3:
        CACHE.popitem(last=False)
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out.update({"id": rid, "label": label, "n_samples": int(len(sig))})
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "HeartApp/1.0"

    def log_message(self, fmt, *args):  # صدای کمتر در کنسول
        pass

    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif u.path == "/api/status":
            self._json(200, status())
        elif u.path == "/api/window":
            q = parse_qs(u.query)
            try:
                res = CACHE[q["id"][0]]
                i = int(q["i"][0])
                if not 0 <= i < len(res["windows"]):
                    raise IndexError
            except (KeyError, IndexError, ValueError):
                self._json(404, {"error": "تحلیل پیدا نشد. دوباره تحلیل کنید."})
                return
            self._json(200, ecg_core.window_view(res, i))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/analyze":
            self._send(404, b"not found", "text/plain")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                raise UserError("حجم فایل‌ها بیش از حد مجاز است.")
            payload = json.loads(self.rfile.read(n))
            self._json(200, analyze(payload))
        except UserError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": f"خطای غیرمنتظره: {type(exc).__name__}: {exc}"})


def free_port(start=8501):
    for p in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise SystemExit("no free port found")


def main(argv=None):
    global MODEL_PATH
    ap = argparse.ArgumentParser(description="Heart rhythm analyzer (local web app)")
    ap.add_argument("--model", help="path to model.joblib (default: next to the program)")
    ap.add_argument("--port", type=int, default=0, help="port (default: first free port from 8501)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    a = ap.parse_args(argv)
    if a.model:
        MODEL_PATH = Path(a.model)
    load_model()
    port = a.port or int(os.environ.get("HEARTAPP_PORT", 0)) or free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"HeartApp is running at {url}")
    print(f"model: {MODEL_PATH}")
    print("Keep this window open while you use the app. Close it (or press Ctrl+C) to stop.")
    if LOAD_ERROR:
        print(f"warning: model not loaded ({LOAD_ERROR})")
    if not (a.no_browser or os.environ.get("HEARTAPP_NO_BROWSER")):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
