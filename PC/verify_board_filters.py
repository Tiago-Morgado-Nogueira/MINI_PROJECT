"""
verify_board_filters.py — checks that the filters RUNNING ON THE BOARD are bit-exact with the
Python fixed-point model (ml/common.py), using a file saved by live_filters.py --save.

  python verify_board_filters.py board_filt.csv --ml C:\\vitis\\MINI_PROJECT\\Training

The board resets both filters when streaming starts ('S'), so the Python model also starts from
zero state at the first saved sample. Needs a recording without lost frames (seq 0,1,2,...).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--ml", default=".", help="folder that contains common.py")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.ml).resolve()))
    from common import fir_fixed, iir_fixed, make_filters  # noqa: E402

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty file")
    chans = ["ax", "ay", "az", "gx", "gy", "gz"]
    seq = np.array([int(r["seq"]) for r in rows])
    raw = np.array([[int(r[f"raw_{c}"]) for c in chans] for r in rows], dtype=np.int16)
    b_fir = np.array([[int(r[f"fir_{c}"]) for c in chans] for r in rows], dtype=np.int16)
    b_iir = np.array([[int(r[f"iir_{c}"]) for c in chans] for r in rows], dtype=np.int16)
    fir_us = np.array([int(r["fir_ticks"]) for r in rows]) * 1e6 / 325e6
    iir_us = np.array([int(r["iir_ticks"]) for r in rows]) * 1e6 / 325e6

    if seq[0] != 0 or np.any(np.diff(seq) != 1):
        sys.exit("The file has lost frames or does not start at seq 0: record again (bit-exact check needs every sample).")

    filt = make_filters()
    p_fir = fir_fixed(raw, filt["fir_q"])
    p_iir = iir_fixed(raw, filt["iir_q"])
    mf = int(np.sum(p_fir != b_fir))
    mi = int(np.sum(p_iir != b_iir))
    print(f"{len(raw)} samples x 6 channels compared")
    print(f"  FIR board vs Python: {mf} mismatches" + ("  -> BIT-EXACT" if mf == 0 else ""))
    print(f"  IIR board vs Python: {mi} mismatches" + ("  -> BIT-EXACT" if mi == 0 else ""))
    if mf or mi:
        print("  (check that filter_coeffs.h on the board was generated with the same CONFIG as common.py)")
    for name, v in (("FIR", fir_us), ("IIR", iir_us)):
        print(f"  {name} execution time on the PS (6 channels): mean {v.mean():.2f} us, "
              f"std {v.std():.2f} us, max {v.max():.2f} us  (sample period 10000 us)")
    sys.exit(0 if (mf == 0 and mi == 0) else 1)


if __name__ == "__main__":
    main()
