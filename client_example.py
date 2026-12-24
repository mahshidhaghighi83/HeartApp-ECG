"""نمونه: اتصال برنامه‌ی دیگری به HeartApp از طریق API محلی.

اول HeartApp را اجرا کنید (مثلاً: python app.py --port 8501 --no-browser) و بعد:
    python client_example.py 100.hea 100.dat 100.atr
یا با فایل CSV (فرکانس نمونه‌برداری با --fs):
    python client_example.py signal.csv --fs 360
"""
import argparse
import base64
import json
import sys
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--url", default="http://127.0.0.1:8501")
ap.add_argument("--fs", type=float, default=360)
a = ap.parse_args()

payload = {"fs": a.fs, "column": 0, "files": [
    {"name": f.replace("\\", "/").split("/")[-1], "b64": base64.b64encode(open(f, "rb").read()).decode()} for f in a.files]}
req = urllib.request.Request(a.url + "/api/analyze", json.dumps(payload).encode(), {"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req))
except urllib.error.HTTPError as e:
    sys.exit("error: " + json.load(e).get("error", str(e)))
print(f"windows: {len(r['windows'])}, flagged: {r['flagged']}, mean heart rate: {r['hr_mean']}")
for w in r["windows"]:
    if w["flag"]:
        print(f"  suspicious window at {w['t0']} s (probability {w['p']})")
