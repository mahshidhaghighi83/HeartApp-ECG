"""هسته‌ی تحلیل ECG: تشخیص ضربان، ساخت فیچر و پیش‌بینی با مدل آموزش‌دیده.

این فایل مستقل است و به پروژه‌ی خط فرمان نیاز ندارد. مدل (model.joblib) خروجی دستور ecg-train است.
"""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

ARRHYTHMIC = set("AaJSVEF")                 # ضربان‌های نابجا: فوق‌بطنی (A a J S)، بطنی (V E)، ترکیبی (F)
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

ECG_FEATURES = [
    "n_beats", "hr_bpm", "rr_mean_ms", "sdnn_ms", "rmssd_ms", "pnn50", "pnn20", "rr_cv", "rr_min_ms",
    "rr_max_ms", "rr_max_min_ratio", "rr_mad_ms", "frac_short_rr", "frac_long_rr", "short_long_pairs",
    "sd1_ms", "sd2_ms", "sd1_sd2",
    "beat_corr_mean", "beat_corr_min", "beat_corr_std", "frac_low_corr",
    "r_amp_mean", "r_amp_cv", "r_amp_max_ratio", "qrs_width_mean_ms", "qrs_width_max_ms", "qrs_width_cv",
]


def detect_r_peaks(x: np.ndarray, fs: float):
    """تشخیص قله‌ی R (روش ساده‌شده‌ی Pan-Tompkins). برمی‌گرداند (محل R ها، سیگنال فیلترشده)."""
    x = np.nan_to_num(x - np.nanmean(x))
    hi = min(40.0, 0.45 * fs)
    xf = signal.sosfiltfilt(signal.butter(2, [0.5, hi], btype="bandpass", fs=fs, output="sos"), x)
    f = signal.sosfiltfilt(signal.butter(2, [5.0, min(15.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos"), x)
    sq = np.gradient(f) ** 2
    w = max(1, int(0.15 * fs))
    integ = np.convolve(sq, np.ones(w) / w, mode="same")
    top = np.percentile(integ, 99.5)
    if top <= 0:
        return np.array([], dtype=int), xf
    cand, props = signal.find_peaks(integ, height=0.03 * top, distance=max(1, int(0.25 * fs)))
    if len(cand) == 0:
        return np.array([], dtype=int), xf
    h = props["peak_heights"]
    local = median_filter(h, size=31, mode="nearest")
    cand = cand[h >= 0.3 * local]
    half = int(0.06 * fs)
    r = []
    for c in cand:
        lo, hi_ = max(0, c - half), min(len(xf), c + half + 1)
        r.append(lo + int(np.argmax(np.abs(xf[lo:hi_]))))
    return np.unique(r).astype(int), xf


def window_features(xf: np.ndarray, r: np.ndarray, fs: float, t0: int, t1: int) -> dict:
    out = {k: np.nan for k in ECG_FEATURES}
    b = r[(r >= t0) & (r < t1)]
    out["n_beats"] = float(len(b))
    if len(b) < 4:
        return out
    rr = np.diff(b) / fs * 1000.0
    med = float(np.median(rr))
    d = np.diff(rr)
    out["hr_bpm"] = 60000.0 / rr.mean()
    out["rr_mean_ms"] = float(rr.mean())
    out["sdnn_ms"] = float(rr.std(ddof=1))
    out["rmssd_ms"] = float(np.sqrt(np.mean(d ** 2)))
    out["pnn50"] = float(np.mean(np.abs(d) > 50))
    out["pnn20"] = float(np.mean(np.abs(d) > 20))
    out["rr_cv"] = float(rr.std(ddof=1) / rr.mean())
    out["rr_min_ms"] = float(rr.min())
    out["rr_max_ms"] = float(rr.max())
    out["rr_max_min_ratio"] = float(rr.max() / rr.min())
    out["rr_mad_ms"] = float(np.median(np.abs(rr - med)))
    out["frac_short_rr"] = float(np.mean(rr < 0.8 * med))
    out["frac_long_rr"] = float(np.mean(rr > 1.2 * med))
    out["short_long_pairs"] = float(np.sum((rr[:-1] < 0.85 * med) & (rr[1:] > 1.15 * med)))
    sd1 = float(np.std(d, ddof=1) / np.sqrt(2))
    sd2 = float(np.sqrt(max(2 * rr.var(ddof=1) - 0.5 * d.var(ddof=1), 1e-9)))
    out["sd1_ms"], out["sd2_ms"], out["sd1_sd2"] = sd1, sd2, sd1 / sd2

    half = int(0.25 * fs)
    hq = int(0.12 * fs)
    segs, amps, widths = [], [], []
    for p in b:
        if p - half < 0 or p + half > len(xf):
            continue
        s = xf[p - half:p + half]
        sd = s.std()
        if sd <= 0:
            continue
        segs.append((s - s.mean()) / sd)
        q = xf[max(0, p - hq):p + hq]
        amps.append(float(q.max() - q.min()))
        widths.append(float(np.sum(np.abs(q - np.median(q)) >= 0.5 * np.max(np.abs(q - np.median(q)))) / fs * 1000.0))
    if len(segs) >= 4:
        segs = np.stack(segs)
        tpl = np.median(segs, axis=0)
        tpl = (tpl - tpl.mean()) / (tpl.std() + 1e-9)
        corr = (segs * tpl).mean(axis=1)
        out["beat_corr_mean"] = float(corr.mean())
        out["beat_corr_min"] = float(corr.min())
        out["beat_corr_std"] = float(corr.std())
        out["frac_low_corr"] = float(np.mean(corr < 0.9))
        amps, widths = np.array(amps), np.array(widths)
        out["r_amp_mean"] = float(amps.mean())
        out["r_amp_cv"] = float(amps.std() / amps.mean()) if amps.mean() > 0 else np.nan
        out["r_amp_max_ratio"] = float(amps.max() / np.median(amps)) if np.median(amps) > 0 else np.nan
        out["qrs_width_mean_ms"] = float(widths.mean())
        out["qrs_width_max_ms"] = float(widths.max())
        out["qrs_width_cv"] = float(widths.std() / widths.mean()) if widths.mean() > 0 else np.nan
    return out


def window_bounds(n_samples: int, fs: float, window_sec: float):
    n = int(window_sec * fs)
    return [(i, i + n) for i in range(0, n_samples - n + 1, n)]


def analyze_signal(bundle: dict, sig: np.ndarray, fs: float, truth_samples=None, truth_symbols=None) -> dict:
    """تحلیل یک سیگنال کامل. اگر حاشیه‌نویسی متخصص داده شود، برچسب واقعی هر پنجره هم برمی‌گردد."""
    if list(bundle["features"]) != ECG_FEATURES:
        raise ValueError("model.joblib was trained with a different feature set than this app")
    wsec = float(bundle["window_sec"])
    wins = window_bounds(len(sig), fs, wsec)
    if not wins:
        raise ValueError(f"recording is shorter than one window ({wsec:g} s)")
    r, xf = detect_r_peaks(sig, fs)
    X = np.array([[window_features(xf, r, fs, t0, t1)[k] for k in ECG_FEATURES] for t0, t1 in wins], dtype=float)
    prob = bundle["model"].predict_proba(X)[:, 1]
    thr = float(bundle["threshold"])

    bad = np.array([], dtype=int)
    truth = None
    if truth_samples is not None and len(truth_samples):
        sym = np.asarray(truth_symbols)
        bad = np.asarray(truth_samples)[np.array([s in ARRHYTHMIC for s in sym], dtype=bool)]
        truth = [int(np.any((bad >= t0) & (bad < t1))) for t0, t1 in wins]

    rows = []
    for i, (t0, t1) in enumerate(wins):
        n_b = int(X[i, 0]) if not np.isnan(X[i, 0]) else 0
        rows.append({"i": i, "t0": round(t0 / fs, 2), "p": round(float(prob[i]), 4), "flag": int(prob[i] >= thr),
                     "hr": None if np.isnan(X[i, 1]) else round(float(X[i, 1]), 1), "beats": n_b,
                     "truth": None if truth is None else truth[i]})
    hrs = X[:, 1][~np.isnan(X[:, 1])]
    return {"windows": rows, "window_sec": wsec, "fs": fs, "duration_sec": round(len(sig) / fs, 1),
            "threshold": thr, "model": bundle.get("model_name", "?"),
            "hr_mean": None if len(hrs) == 0 else round(float(hrs.mean()), 1),
            "flagged": int(sum(w["flag"] for w in rows)), "has_truth": truth is not None,
            "_xf": xf, "_r": r, "_bad": bad}


def window_view(res: dict, i: int, max_points: int = 2400) -> dict:
    """نمونه‌های یک پنجره برای رسم نمودار."""
    fs, wsec = res["fs"], res["window_sec"]
    t0 = int(i * wsec * fs)
    t1 = int(t0 + wsec * fs)
    y = res["_xf"][t0:t1]
    step = max(1, int(np.ceil(len(y) / max_points)))
    r = res["_r"][(res["_r"] >= t0) & (res["_r"] < t1)] - t0
    bad = res["_bad"][(res["_bad"] >= t0) & (res["_bad"] < t1)] - t0
    return {"t0": t0 / fs, "dt": step / fs, "window_sec": wsec,
            "y": [round(float(v), 3) for v in y[::step]],
            "r": [int(v // step) for v in r], "bad": [int(v // step) for v in bad]}


# ------------------------------------------------------------ خواندن ورودی
def read_wfdb(stem: str, need_annotations: bool):
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError("the wfdb package is missing: pip install wfdb") from exc
    rec = wfdb.rdrecord(stem)
    names = [str(n).upper() for n in rec.sig_name]
    idx = 0
    for pref in ("MLII", "II"):
        if pref in names:
            idx = names.index(pref)
            break
    sig = np.asarray(rec.p_signal[:, idx], dtype=float)
    smp, sym = None, None
    if need_annotations:
        ann = wfdb.rdann(stem, "atr")
        symbols = np.asarray(ann.symbol)
        samples = np.asarray(ann.sample)
        keep = np.array([s in BEAT_SYMBOLS for s in symbols], dtype=bool)
        smp, sym = samples[keep], list(symbols[keep])
    return sig, float(rec.fs), smp, sym


def read_text_signal(data: bytes, column: int = 0):
    """CSV یا متن ساده: یک عدد در هر خط (یا چند ستون جداشده با کاما، فاصله یا tab). خط‌های متنی نادیده گرفته می‌شوند."""
    vals = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.replace(",", " ").replace(";", " ").replace("\t", " ").split()
        if len(parts) <= column:
            continue
        try:
            vals.append(float(parts[column]))
        except ValueError:
            continue
    if len(vals) < 100:
        raise ValueError("fewer than 100 numeric samples were found in the text file")
    return np.asarray(vals, dtype=float)
