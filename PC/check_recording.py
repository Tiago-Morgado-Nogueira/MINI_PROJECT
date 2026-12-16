"""
check_recording.py — look at recordings right after you make them.

  python check_recording.py data/raw/u01/s01/circle_001.csv     # plot one recording
  python check_recording.py --summary data/raw                    # dataset table (for the report)

Single-recording view: timing statistics (real sample rate, jitter, gaps),
the six channels in physical units with the cued gesture windows shaded,
and a Welch PSD per channel. Use the PSDs of the training sessions to choose
the FIR/IIR cutoff later.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from imu_protocol import CHANNELS


def load(csv_path: Path):
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding=None)
    with open(csv_path.with_suffix(".json")) as f:
        meta = json.load(f)
    return data, meta


def to_physical(data, meta):
    acc = np.stack([data[c] for c in CHANNELS[:3]], axis=1) / meta["accel_lsb_per_g"]
    gyr = np.stack([data[c] for c in CHANNELS[3:]], axis=1) / meta["gyro_lsb_per_dps"]
    return acc, gyr


def timing_report(data, meta):
    t = data["t_us"].astype(np.float64) / 1e6
    dt = np.diff(t)
    nominal = 1.0 / meta["fs_hz"]
    seq = data["seq"]
    gaps = int(np.sum(np.diff(seq) - 1))
    print(f"  samples          : {len(t)}  ({t[-1] - t[0]:.2f} s)")
    print(f"  nominal fs       : {meta['fs_hz']} Hz")
    print(f"  measured fs      : {1.0 / dt.mean():.3f} Hz")
    print(f"  dt jitter (std)  : {dt.std() * 1e6:.1f} us   (max dt {dt.max() * 1e3:.2f} ms, nominal {nominal * 1e3:.2f} ms)")
    print(f"  seq gaps (UART)  : {gaps}")
    print(f"  missed ticks     : {int(data['missed'].sum())}")
    print(f"  I2C errors       : {int(data['i2c_err'].sum())}")
    print(f"  cues             : {len(meta['cue_seq'])} (expected {meta['protocol']['reps']})")


def saturation_report(data, meta):
    for c in CHANNELS:
        n = int(np.sum(np.abs(data[c].astype(np.int32)) >= 32767))
        if n:
            print(f"  WARNING: {c} saturated in {n} samples -> increase the range in the firmware")


def plot(data, meta, title):
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    acc, gyr = to_physical(data, meta)
    fs = meta["fs_hz"]
    t = (data["t_us"] - data["t_us"][0]) / 1e6
    seq0 = data["seq"][0]
    g_len = meta["protocol"]["gesture_s"]

    fig, ax = plt.subplots(3, 1, figsize=(12, 9))
    for i, c in enumerate(CHANNELS[:3]):
        ax[0].plot(t, acc[:, i], label=c, lw=0.8)
    for i, c in enumerate(CHANNELS[3:]):
        ax[1].plot(t, gyr[:, i], label=c, lw=0.8)
    for a in ax[:2]:
        for cue in meta["cue_seq"]:
            t_cue = (cue - seq0) / fs
            a.axvspan(t_cue, t_cue + g_len, color="tab:orange", alpha=0.15)
        a.legend(loc="upper right", ncol=3)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("acceleration [g]")
    ax[1].set_ylabel("angular rate [deg/s]")
    ax[1].set_xlabel("time [s]  (shaded = cued gesture windows)")

    for i, c in enumerate(CHANNELS):
        x = acc[:, i] if i < 3 else gyr[:, i - 3] / 100.0
        f, p = welch(x - x.mean(), fs=fs, nperseg=min(256, len(x)))
        ax[2].semilogy(f, p, label=c if i < 3 else f"{c} (/100)", lw=0.8)
    ax[2].set_xlabel("frequency [Hz]")
    ax[2].set_ylabel("PSD")
    ax[2].legend(loc="upper right", ncol=3)
    ax[2].grid(alpha=0.3, which="both")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def summary(root: Path, out_csv: Path | None):
    rows = []
    for js in sorted(root.rglob("*.json")):
        with open(js) as f:
            m = json.load(f)
        rows.append(m)
    if not rows:
        print("No recordings found.")
        return
    reps = defaultdict(int)
    recs = defaultdict(int)
    users, sessions = set(), set()
    lost = 0
    for m in rows:
        key = (m["user"], m["session"], m["label"])
        reps[key] += len(m["cue_seq"])
        recs[key] += 1
        users.add(m["user"])
        sessions.add((m["user"], m["session"]))
        lost += m["stats"]["lost_frames_uart"] + m["stats"]["missed_ticks_sampling"]
    labels = sorted({k[2] for k in reps})
    print(f"{len(rows)} recordings, {len(users)} user(s), {len(sessions)} session(s), total lost/missed samples: {lost}\n")
    header = ["user", "session", *labels]
    print("  ".join(f"{h:>9}" for h in header))
    table = []
    for u, s in sorted(sessions):
        row = [u, s, *[reps.get((u, s, l), 0) for l in labels]]
        table.append(row)
        print("  ".join(f"{str(v):>9}" for v in row))
    totals = ["total", "", *[sum(reps.get((u, s, l), 0) for u, s in sessions) for l in labels]]
    print("  ".join(f"{str(v):>9}" for v in totals))
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(table + [totals])
        print(f"\nWritten {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--summary", action="store_true", help="table of repetitions per user/session/class")
    ap.add_argument("--summary-csv", type=Path)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summary(args.path, args.summary_csv)
        return
    data, meta = load(args.path)
    print(f"{args.path}  [{meta['label']}, user {meta['user']}, session {meta['session']}]")
    timing_report(data, meta)
    saturation_report(data, meta)
    if not args.no_plot:
        plot(data, meta, f"{args.path.name} - {meta['label']}")


if __name__ == "__main__":
    main()
