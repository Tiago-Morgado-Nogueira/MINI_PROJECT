"""
plot_board_filters.py — report figure from a file saved by live_filters.py --save.
Shows raw vs FIR vs IIR computed ON THE BOARD, for all 6 channels, in a chosen time interval.

  python plot_board_filters.py board_filt.csv                      # picks the most active 6 s
  python plot_board_filters.py board_filt.csv --start 40 --length 6
  python plot_board_filters.py board_filt.csv --out fig_board_filters.png
  python plot_board_filters.py board_filt.csv --overview           # whole recording, to find the gestures
"""
import argparse
import csv

import numpy as np

CH = ["ax", "ay", "az", "gx", "gy", "gz"]
ACC_LSB_G = 1000 / 0.122      # LSM6DSO32, +/-4 g
GYR_LSB_DPS = 1000 / 17.5     # LSM6DSO32, +/-500 dps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--start", type=float, help="start time [s]; default = most active interval")
    ap.add_argument("--length", type=float, default=6.0, help="seconds shown")
    ap.add_argument("--out", default="fig_board_filters.png")
    ap.add_argument("--overview", action="store_true", help="plot the whole recording (gyro, raw) to find good intervals")
    args = ap.parse_args()

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    t = np.array([int(r["t_us"]) for r in rows]) / 1e6
    get = lambda pre: np.array([[int(r[f"{pre}_{c}"]) for c in CH] for r in rows], dtype=float)
    raw, fir, iir = get("raw"), get("fir"), get("iir")
    scale = np.array([1 / ACC_LSB_G] * 3 + [1 / GYR_LSB_DPS] * 3)
    raw, fir, iir = raw * scale, fir * scale, iir * scale
    fir_us = np.array([int(r["fir_ticks"]) for r in rows]) * 1e6 / 325e6
    iir_us = np.array([int(r["iir_ticks"]) for r in rows]) * 1e6 / 325e6

    if args.overview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(16, 4))
        for k in range(3, 6):
            ax.plot(t - t[0], raw[:, k], lw=0.6, label=CH[k])
        ax.set_xticks(np.arange(0, t[-1] - t[0] + 1, 5))
        ax.set_xlabel("time [s]  (pick a --start value where there is a clear gesture)")
        ax.set_ylabel("gyro raw [deg/s]")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = "fig_board_overview.png"
        fig.savefig(out, dpi=120)
        print(f"saved {out}")
        return

    n = int(args.length * 100)
    if args.start is None:                     # most motion in the gyro = most interesting interval
        energy = np.convolve(np.abs(np.diff(raw[:, 3:], axis=0)).sum(axis=1), np.ones(n), "valid")
        i0 = int(np.argmax(energy[100:])) + 100 if len(energy) > 100 else 0
    else:
        i0 = int(np.searchsorted(t, t[0] + args.start))
    sl = slice(i0, min(i0 + n, len(t)))
    tt = t[sl] - t[sl][0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 2, figsize=(12, 7.5), sharex=True)
    for k, c in enumerate(CH):
        a = ax[k % 3, k // 3]
        a.plot(tt, raw[sl, k], color="0.6", lw=0.8, label="raw")
        a.plot(tt, fir[sl, k], lw=1.3, label="FIR (board)")
        a.plot(tt, iir[sl, k], lw=1.3, label="IIR (board)")
        a.set_ylabel(f"{c} [{'g' if k < 3 else 'deg/s'}]")
        a.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, ncol=3)
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    fig.suptitle(f"Filters running on the ZYNQ PS (bit-exact with the Python model). "
                 f"Execution time per sample, 6 channels: FIR {fir_us.mean():.1f} us, IIR {iir_us.mean():.1f} us",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}  (interval {t[sl][0] - t[0]:.1f}-{t[sl][-1] - t[0]:.1f} s of the recording)")


if __name__ == "__main__":
    main()
