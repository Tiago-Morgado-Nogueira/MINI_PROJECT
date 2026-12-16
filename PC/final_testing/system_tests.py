"""
system_tests.py - live acquisition tests on the board (task 6 of the assignment).

  1. sampling: real sample rate from the board timestamps, sequence gaps, dropped/I2C-error counters
  2. stall test: the main loop is blocked for 55 ms on purpose ('K'); the ~5 lost samples must appear
     as a sequence gap AND in the dropped counter (data are never lost silently)
  3. filter cost and start-up transient: time per sample of raw / FIR / IIR (6 channels) and the
     I2C read, measured on the board; how long the filtered signal needs to settle after a reset
  4. sustainable prediction rate: continuous classification with decreasing hop; predictions per
     second, stage times and dropped samples for each hop
Writes <out>/system_tests.json and .md.

  python system_tests.py --port COM10 [--model cnn]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from gesture_protocol import FILTERS, MODELS, Board, Result, Trace, us


def collect(b, seconds):
    end, tr, res = time.time() + seconds, [], []
    while time.time() < end:
        for f in b.frames():
            if isinstance(f, Trace):
                tr.append(f)
            elif isinstance(f, Result):
                res.append(f)
    return tr, res


def st(v):
    v = np.asarray(v, float)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())} if v.size else {"n": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--model", default="cnn", choices=["cnn", "snn"])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", default="results_board")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = {}
    b = Board(a.port)
    b.ping()
    b.stop()
    sw = b.swap(0 if a.model == "cnn" else 1)
    if sw.status:
        raise SystemExit("model swap failed: upload the bitstreams first (replay_eval.py --bitstreams ...)")
    b.sw_ref(False)
    b.continuous(0)
    b.set_filter(2)
    b.start()
    b.trace(True)

    # 1. sampling
    print(f"1. sampling for {a.seconds:.0f} s ...")
    tr, _ = collect(b, a.seconds)
    seqs = np.array([t.seq for t in tr])
    t_us = np.array([t.t_us for t in tr], float)
    gaps = np.diff(seqs)
    s = b.status()
    R["sampling"] = {"frames": len(tr), "fs_measured_hz": float((len(tr) - 1) / ((t_us[-1] - t_us[0]) / 1e6)),
                     "period_us": st(np.diff(t_us)), "sequence_gaps": int(np.sum(gaps != 1)),
                     "dropped_counter": s.dropped_total, "i2c_errors": s.i2c_errors}
    print("  ", R["sampling"])

    # 2. stall
    print("2. stall test (55 ms) ...")
    d0 = b.status().dropped_total
    b.stall(55)
    tr, _ = collect(b, 2)
    gaps = np.diff([t.seq for t in tr])
    R["stall_test"] = {"stall_ms": 55, "expected_lost": 5, "largest_sequence_gap": int(gaps.max()) - 1,
                       "dropped_counter_increase": b.status().dropped_total - d0,
                       "frames_with_missed_flag": int(sum(1 for t in tr if t.missed))}
    print("  ", R["stall_test"])

    # 3. filters
    R["filters"] = {}
    for f in (0, 1, 2):
        b.set_filter(f)
        tr, _ = collect(b, 5)
        raw = np.array([t.raw for t in tr], float)
        flt = np.array([t.filt for t in tr], float)
        err = np.abs(flt - raw).max(1)
        settle = int(np.argmax(err < 0.05 * np.abs(raw).max())) if f else 0
        R["filters"][FILTERS[f]] = {"filter_time_us_6ch": st([us(t.filter_ticks) for t in tr]),
                                    "i2c_read_us": st([us(t.i2c_ticks) for t in tr]),
                                    "startup_settle_samples": settle}
        print(f"   {FILTERS[f]}: {R['filters'][FILTERS[f]]['filter_time_us_6ch']['mean']:.2f} us/sample, "
              f"I2C {R['filters'][FILTERS[f]]['i2c_read_us']['mean']:.0f} us, settles after {settle} samples")
    b.set_filter(2)
    time.sleep(1.5)
    b.trace(False)
    # 4. prediction rate
    R["prediction_rate"] = {}
    for hop in (100, 50, 20, 10, 5):
        d0 = b.status().dropped_total
        b.continuous(hop)
        collect(b, 3.2)                       # drain warm-up results before measuring the rate
        _, res = collect(b, 8)
        print("results:", len(res))
        try:
            print(b.status())
        except TimeoutError:
            print("placa muda")
        b.continuous(0)
        R["prediction_rate"][hop] = {"hop_ms": hop * 10, "predictions_per_s": len(res) / 8,
                                     "expected_per_s": 100 / hop, "dropped_during": b.status().dropped_total - d0,
                                     "accelerator_us": st([us(r.t_infer) for r in res]),
                                     "window_build_us": st([us(r.t_build) for r in res]),
                                     "axi_write_us": st([us(r.t_xfer) for r in res])}
        print(f"   hop {hop:3d} samples: {len(res) / 8:.1f} predictions/s (expected {100 / hop:.1f}), "
              f"dropped {R['prediction_rate'][hop]['dropped_during']}")
    b.trace(False)
    b.stop()
    b.close()
    R["model"] = a.model.upper()
    (out / "system_tests.json").write_text(json.dumps(R, indent=2))
    L = [f"# System tests ({R['model']}, IIR)", "", f"Sampling: {R['sampling']}", "", f"Stall test: {R['stall_test']}", "",
         "| filter | time per sample, 6 ch [us] | I2C read [us] | settles after [samples] |", "|---|---|---|---|"]
    for k, v in R["filters"].items():
        L.append(f"| {k} | {v['filter_time_us_6ch']['mean']:.2f} +- {v['filter_time_us_6ch']['std']:.2f} "
                 f"(n={v['filter_time_us_6ch']['n']}) | {v['i2c_read_us']['mean']:.0f} | {v['startup_settle_samples']} |")
    L += ["", "| hop | predictions/s | expected | dropped | accelerator [us] |", "|---|---|---|---|---|"]
    for k, v in R["prediction_rate"].items():
        L.append(f"| {v['hop_ms']} ms | {v['predictions_per_s']:.2f} | {v['expected_per_s']:.2f} | {v['dropped_during']} | "
                 f"{v['accelerator_us'].get('mean', float('nan')):.1f} |")
    (out / "system_tests.md").write_text("\n".join(L) + "\n")
    print(f"written {out}/system_tests.json and .md")


if __name__ == "__main__":
    main()
