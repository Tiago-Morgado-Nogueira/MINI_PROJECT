"""
replay_eval.py - deterministic replay of every held-out window through the BOARD, for both models.

For each model (DFX swap between them): every val+test window is sent to the board ('R'), the
accelerator classifies it and the ARM also runs the software reference (same C code). Checks:
  * hardware == Python integer model (logits, class, SNN spike counts): numerical deviation and agreement
  * hardware == ARM software reference (status bit in the RESULT frame)
  * accuracy, per-class precision/recall and confusion matrix on the test split, as deployed
  * timing of every stage, repeated --repeat times (mean, std, min, max, number of runs)
  * robustness: corrupted frame (bad checksum) and truncated frame must be rejected, and the next
    valid frame must still give the exact result
Writes <out>/board_replay.json and board_replay.md.

  python replay_eval.py --port COM10 --set replay_set_iir.npz [--bitstreams rm_cnn.bin rm_snn.bin]
  (the bitstreams only need to be uploaded once per power-up)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from gesture_protocol import CLASSES, MODELS, Board, us


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


def per_class(y, p):
    out = {}
    for k, c in enumerate(CLASSES):
        tp = int(np.sum((p == k) & (y == k)))
        out[c] = {"precision": tp / max(1, int(np.sum(p == k))), "recall": tp / max(1, int(np.sum(y == k))),
                  "support": int(np.sum(y == k))}
    return out


def confusion(y, p):
    m = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def robustness(board, x, exp_logits):
    res = {}
    try:
        board.replay(x, corrupt=True)
        res["bad_checksum"] = "ACCEPTED (wrong)"
    except RuntimeError as e:
        res["bad_checksum"] = f"rejected: {e}"
    try:
        board.replay(x, truncate=True, timeout=2.5)
        res["truncated"] = "ACCEPTED (wrong)"
    except (RuntimeError, TimeoutError) as e:
        res["truncated"] = f"rejected: {e}"
    time.sleep(0.3)
    r = board.replay(x)
    res["valid_after_errors_exact"] = bool(tuple(r.logits) == tuple(int(v) for v in exp_logits))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="COM10, /dev/ttyUSB1 or socket://localhost:7000")
    ap.add_argument("--set", default="replay_set_iir.npz")
    ap.add_argument("--models", nargs="+", default=["cnn", "snn"], choices=["cnn", "snn"])
    ap.add_argument("--repeat", type=int, default=3, help="passes over all windows (timing variability)")
    ap.add_argument("--bitstreams", nargs=2, metavar=("CNN_BIN", "SNN_BIN"))
    ap.add_argument("--no-sw", action="store_true", help="do not run the ARM software reference")
    ap.add_argument("--out", default="results_board")
    a = ap.parse_args()

    d = np.load(a.set)
    X, y, split = d["X"], d["y"], d["split"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = Board(a.port)
    info, st = b.ping()
    print(f"board: WHO_AM_I {info.who_am_i:#04x}, model loaded {MODELS[st.model]}, bitstreams in DDR: "
          f"CNN {st.cnn_bit_size} B, SNN {st.snn_bit_size} B")
    b.stop()                                     # replay with the acquisition stopped
    report = {"set": a.set, "condition": str(d["condition"]), "n_windows": int(len(y)), "repeat": a.repeat}
    if a.bitstreams:
        for m, path in enumerate(a.bitstreams):
            n, t = b.upload_bitstream(m, path)
            print(f"uploaded {MODELS[m]} partial bitstream: {n} bytes in {t:.1f} s")
            report[f"{MODELS[m].lower()}_bitstream_bytes"] = n
    b.sw_ref(not a.no_sw)

    for name in a.models:
        m = 0 if name == "cnn" else 1
        sw = b.swap(m)
        if sw.status:
            raise SystemExit(f"swap to {MODELS[m]} failed (status {sw.status}); upload the bitstreams with --bitstreams")
        exp = d[f"{name}_logits"]
        rows, t_pc = [], []
        for r in range(a.repeat):
            for i in range(len(y)):
                t0 = time.perf_counter()
                res = b.replay(X[i])
                t_pc.append((time.perf_counter() - t0) * 1e6)
                rows.append((r, i, res))
            print(f"  {MODELS[m]} pass {r + 1}/{a.repeat} done")
        first = [res for r, i, res in rows if r == 0]
        hw_logits = np.array([res.logits for res in first])
        hw_cls = np.array([res.cls for res in first])
        dev = np.abs(hw_logits - exp)
        exact = np.all(dev == 0, axis=1)
        rep = {"swap_us": us(sw.ticks), "bitstream_bytes": sw.size,
               "hw_vs_python": {"logits_exact": f"{exact.sum()}/{len(y)}", "max_abs_logit_deviation": int(dev.max()),
                                "class_agreement": float(np.mean(hw_cls == exp.argmax(1)))},
               "hw_vs_arm_sw": {"mismatches": int(sum(1 for _, _, res in rows if res.status & 4)),
                                "runs_compared": int(sum(1 for _, _, res in rows if res.sw_cls != 255))},
               "repeat_consistency": bool(all(tuple(res.logits) == tuple(first[i].logits) for _, i, res in rows))}
        if name == "snn":
            sp = np.array([res.spikes for res in first])
            rep["hw_vs_python"]["spike_counts_exact"] = f"{int(np.all(sp == d['snn_spikes'], axis=1).sum())}/{len(y)}"
            rep["spikes_per_window_mean"] = dict(zip(["input", "layer1", "layer2"], sp.mean(0).round(1).tolist()))
        for s in ("val", "test"):
            k = split == s
            rep[f"accuracy_{s}"] = float(np.mean(hw_cls[k] == y[k]))
        k = split == "test"
        rep["per_class_test"] = per_class(y[k], hw_cls[k])
        rep["confusion_test"] = confusion(y[k], hw_cls[k]).tolist()
        rep["timing_us"] = {
            "axi_write_window": stats([us(res.t_xfer) for _, _, res in rows]),
            "accelerator": stats([us(res.t_infer) for _, _, res in rows]),
            "axi_read_result": stats([us(res.t_read) for _, _, res in rows]),
            "arm_software_reference": stats([us(res.t_sw) for _, _, res in rows if res.sw_cls != 255] or [0]),
            "uart_result_frame": stats([us(res.t_uart_prev) for _, _, res in rows[1:]]),
            "pc_round_trip_incl_uart": stats(t_pc)}
        rep["robustness"] = robustness(b, X[0], exp[0])
        report[name] = rep
        t = rep["timing_us"]
        print(f"{MODELS[m]}: HW==Python {rep['hw_vs_python']['logits_exact']}, HW==ARM-SW mismatches "
              f"{rep['hw_vs_arm_sw']['mismatches']}, test acc {rep['accuracy_test'] * 100:.1f} %, "
              f"accelerator {t['accelerator']['mean']:.1f} +- {t['accelerator']['std']:.1f} us, "
              f"ARM SW {t['arm_software_reference']['mean']:.0f} us, robustness {rep['robustness']}")
    b.close()
    (out / "board_replay.json").write_text(json.dumps(report, indent=2))
    write_md(report, out / "board_replay.md")
    print(f"written {out}/board_replay.json and .md")


def write_md(r, path):
    L = [f"# Board replay ({r['condition']}, {r['n_windows']} val+test windows, {r['repeat']} passes)", ""]
    for name in ("cnn", "snn"):
        if name not in r:
            continue
        x = r[name]
        L += [f"## {name.upper()}", "",
              f"- HW vs Python integer model: logits exact {x['hw_vs_python']['logits_exact']}, max |deviation| "
              f"{x['hw_vs_python']['max_abs_logit_deviation']}, class agreement {x['hw_vs_python']['class_agreement'] * 100:.1f} %"
              + (f", spike counts exact {x['hw_vs_python']['spike_counts_exact']}" if "spike_counts_exact" in x["hw_vs_python"] else ""),
              f"- HW vs ARM software reference: {x['hw_vs_arm_sw']['mismatches']} mismatches in {x['hw_vs_arm_sw']['runs_compared']} runs",
              f"- deployed accuracy: val {x['accuracy_val'] * 100:.1f} %, test {x['accuracy_test'] * 100:.1f} %",
              f"- robustness: {x['robustness']}", "",
              "| stage | mean [us] | std | min | max | runs |", "|---|---|---|---|---|---|"]
        for k, s in x["timing_us"].items():
            L.append(f"| {k} | {s['mean']:.1f} | {s['std']:.1f} | {s['min']:.1f} | {s['max']:.1f} | {s['n']} |")
        L += ["", "Confusion (test, rows = true): " + str(x["confusion_test"]), ""]
    path.write_text("\n".join(L))


if __name__ == "__main__":
    main()
