"""
common.py — shared pieces of the Mini Project ML pipeline (no deep-learning framework needed).

  * loading the recordings written by pc/logger.py
  * the FIR and IIR low-pass filters: design, float reference and BIT-EXACT fixed-point
    versions (the fixed-point code is what the PS will run in C, line by line)
  * cutting labelled windows and the session-based train/val/test split

All sizes/choices live in CONFIG so the report can quote them from one place.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

CONFIG = {
    "fs": 100.0,                      # Hz, sensor sampling rate
    "classes": ["circle", "square", "triangle", "line", "idle"],
    "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
    # session-based split, fixed BEFORE looking at any result
    "split": {"train": ["s01", "s02", "s03"], "val": ["s04"], "test": ["s05"]},
    "window": 300,                    # samples = 3.0 s = the cued gesture window
    "train_shifts": list(range(-40, 41, 10)),   # augmentation: window start jitter (samples), train only
    "rest_idle_from": ["line"],       # rest periods of these recordings become extra 'idle' windows
                                      # (they contain the slow return movement of the line gesture)
    # filters
    "cutoff_hz": 10.0,
    "fir_taps": 25,                   # linear phase, delay = (N-1)/2 = 12 samples = 120 ms
    "iir_order": 4,                   # Butterworth, 2 biquads
    # fixed point
    "fir_coef_frac": 15,              # FIR coefficients Q1.15 (int16)
    "iir_coef_frac": 29,              # IIR coefficients Q2.29 (int32)  -> see filter report for Q2.13 comparison
    "iir_state_frac": 8,              # IIR internal signal has 8 extra fractional bits (int32)
}

CONDITIONS = ["raw", "fir", "iir"]


# ----------------------------------------------------------------------------- loading
@dataclass
class Recording:
    path: Path
    user: str
    session: str
    label: str
    counts: np.ndarray          # (N, 6) int16 raw sensor counts
    seq: np.ndarray             # (N,)
    cue_idx: np.ndarray         # indices into counts where each cue (GO) happens
    gesture_len: int            # samples
    meta: dict = field(repr=False)


def load_recordings(root, sessions=None, users=None):
    """Loads every <root>/<user>/<session>/<label>_NNN.csv (+ .json). Skips s00 (tests)."""
    root = Path(root)
    recs = []
    for js in sorted(root.rglob("*.json")):
        meta = json.loads(js.read_text())
        if meta["session"] == "s00":
            continue
        if sessions is not None and meta["session"] not in sessions:
            continue
        if users is not None and meta["user"] not in users:
            continue
        data = np.genfromtxt(js.with_suffix(".csv"), delimiter=",", names=True, dtype=None, encoding=None)
        counts = np.stack([data[c] for c in CONFIG["channels"]], axis=1).astype(np.int16)
        seq = np.asarray(data["seq"], dtype=np.int64)
        # cue_seq is a sample sequence number; convert to an index (robust to any lost frame)
        cue_idx = np.searchsorted(seq, np.asarray(meta["cue_seq"], dtype=np.int64))
        g_len = int(round(meta["protocol"]["gesture_s"] * meta["fs_hz"]))
        recs.append(Recording(js.with_suffix(".csv"), meta["user"], meta["session"], meta["label"],
                              counts, seq, cue_idx, g_len, meta))
    return recs


def counts_to_physical(counts, meta):
    """int16 counts -> float (g for accel, deg/s for gyro)."""
    x = counts.astype(np.float64)
    out = np.empty_like(x)
    out[:, :3] = x[:, :3] / meta["accel_lsb_per_g"]
    out[:, 3:] = x[:, 3:] / meta["gyro_lsb_per_dps"]
    return out


# ----------------------------------------------------------------------------- filters
def design_fir():
    return signal.firwin(CONFIG["fir_taps"], CONFIG["cutoff_hz"], fs=CONFIG["fs"], window="hamming")


def design_iir():
    return signal.butter(CONFIG["iir_order"], CONFIG["cutoff_hz"], fs=CONFIG["fs"], output="sos")


def quantize_fir(h, frac=None):
    frac = CONFIG["fir_coef_frac"] if frac is None else frac
    q = np.round(h * (1 << frac)).astype(np.int64)
    return np.clip(q, -(1 << 15), (1 << 15) - 1) if frac == 15 else q


def quantize_sos(sos, frac=None, bits=32):
    """Each row: b0 b1 b2 a0 a1 a2 -> integers with `frac` fractional bits (a0 implied = 1)."""
    frac = CONFIG["iir_coef_frac"] if frac is None else frac
    q = np.round(sos * (1 << frac)).astype(np.int64)
    lim = (1 << (bits - 1)) - 1
    return np.clip(q, -lim - 1, lim)


def sat16(x):
    return np.clip(x, -32768, 32767)


def rshift_round(x, n):
    """Arithmetic shift right with round-half-up, exactly like (x + (1 << (n-1))) >> n in C."""
    return (x + (1 << (n - 1))) >> n


def fir_fixed(x_counts, h_q, frac=None):
    """Causal fixed-point FIR, per channel. x: (N, C) int16 counts -> (N, C) int16.
    C equivalent: int64 acc = sum(h[k] * x[n-k]); y = sat16((acc + 2^14) >> 15). State starts at 0."""
    frac = CONFIG["fir_coef_frac"] if frac is None else frac
    x = x_counts.astype(np.int64)
    n, c = x.shape
    acc = np.zeros((n, c), dtype=np.int64)
    for k, hk in enumerate(h_q):
        acc[k:] += int(hk) * x[: n - k]
    return sat16(rshift_round(acc, frac)).astype(np.int16)


def iir_fixed(x_counts, sos_q, coef_frac=None, state_frac=None):
    """Causal fixed-point IIR, cascade of Direct-Form-I biquads, per channel.
    Signals inside the cascade are int32 with `state_frac` extra fractional bits.
    C equivalent per biquad:
        int64 acc = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2;
        int32 y0  = (acc + 2^(F-1)) >> F;   // F = coef_frac
    Output: sat16(round(y >> state_frac))."""
    cf = CONFIG["iir_coef_frac"] if coef_frac is None else coef_frac
    sf = CONFIG["iir_state_frac"] if state_frac is None else state_frac
    x = x_counts.astype(np.int64) << sf
    n, c = x.shape
    for b0, b1, b2, _a0, a1, a2 in sos_q.tolist():
        y = np.zeros((n, c), dtype=np.int64)
        x1 = x2 = y1 = y2 = np.zeros(c, dtype=np.int64)
        for i in range(n):
            x0 = x[i]
            acc = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            y0 = rshift_round(acc, cf)
            y0 = np.clip(y0, -(1 << 31), (1 << 31) - 1)     # int32 saturation
            y[i] = y0
            x2, x1, y2, y1 = x1, x0, y1, y0
        x = y
    return sat16(rshift_round(x, sf)).astype(np.int16)


def apply_condition(counts, condition, filters=None):
    """Runs the chosen preprocessing over a whole continuous recording (causal, with state).
    Returns int16 counts, exactly what the PS will produce."""
    if condition == "raw":
        return counts.copy()
    filters = filters or make_filters()
    if condition == "fir":
        return fir_fixed(counts, filters["fir_q"])
    if condition == "iir":
        return iir_fixed(counts, filters["iir_q"])
    raise ValueError(condition)


def make_filters():
    h = design_fir()
    sos = design_iir()
    return {"fir": h, "fir_q": quantize_fir(h), "iir": sos, "iir_q": quantize_sos(sos)}


# ----------------------------------------------------------------------------- windows
def cut_windows(rec, x, shifts=(0,), with_rest_idle=False):
    """Labelled windows from one (already filtered) recording.
    Gesture windows start at each cue (+ shift). Rest windows (label idle) start where the
    gesture window ends; they are only taken when with_rest_idle is True."""
    W = CONFIG["window"]
    lab = CONFIG["classes"].index(rec.label)
    idle = CONFIG["classes"].index("idle")
    X, y = [], []
    for k, c in enumerate(rec.cue_idx):
        for s in shifts:
            a = int(c) + s
            if a >= 0 and a + W <= len(x):
                X.append(x[a:a + W])
                y.append(lab)
        if with_rest_idle and k + 1 < len(rec.cue_idx):         # rest between this cue and the next
            for s in shifts:
                a = int(c) + rec.gesture_len + s
                if a >= 0 and a + W <= int(rec.cue_idx[k + 1]) + max(shifts) and a + W <= len(x):
                    X.append(x[a:a + W])
                    y.append(idle)
    return X, y


def build_dataset(recs, condition, filters=None):
    """Returns dict split -> (X int16 (N, W, 6), y int (N,), sessions list)."""
    filters = filters or make_filters()
    out = {}
    for split, sessions in CONFIG["split"].items():
        X, y = [], []
        shifts = CONFIG["train_shifts"] if split == "train" else [0]
        for rec in recs:
            if rec.session not in sessions:
                continue
            xf = apply_condition(rec.counts, condition, filters)
            Xi, yi = cut_windows(rec, xf, shifts, with_rest_idle=rec.label in CONFIG["rest_idle_from"])
            X += Xi
            y += yi
        out[split] = (np.asarray(X, dtype=np.int16).reshape(-1, CONFIG["window"], 6), np.asarray(y, dtype=np.int64))
    return out


def fit_normalization(X_train):
    """Per-channel mean/std from the TRAIN split only (counts)."""
    flat = X_train.reshape(-1, X_train.shape[-1]).astype(np.float64)
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6


def normalize(X, mean, std):
    return ((X.astype(np.float64) - mean) / std).astype(np.float32)
