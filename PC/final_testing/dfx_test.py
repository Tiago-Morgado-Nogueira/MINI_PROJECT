"""
dfx_test.py - DFX bonus: CNN -> SNN -> CNN ... exchange at runtime, without rebooting the PS.

For every exchange (acquisition running, IIR filter, so the cost in lost samples is measured):
  * time of decouple + PCAP partial reconfiguration + reconnect (measured on the board)
  * samples that could not be acquired during the exchange (counted, never silent)
  * first inference after the exchange and verification of the next --n-check replayed windows
    against the Python integer model of the loaded model (bit-exact)
  * hardware identity: the CNN writes spike counts 0, the SNN > 0
Writes <out>/dfx_test.json and .md.

  python dfx_test.py --port COM10 --set replay_set_iir.npz [--bitstreams rm_cnn.bin rm_snn.bin]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from gesture_protocol import MODELS, Board, us


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--set", default="replay_set_iir.npz")
    ap.add_argument("--bitstreams", nargs=2, metavar=("CNN_BIN", "SNN_BIN"))
    ap.add_argument("--cycles", type=int, default=5, help="number of CNN->SNN->CNN cycles")
    ap.add_argument("--n-check", type=int, default=20)
    ap.add_argument("--out", default="results_board")
    a = ap.parse_args()
    d = np.load(a.set)
    X = d["X"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = Board(a.port)
    b.ping()
    b.stop()
    sizes = {}
    if a.bitstreams:
        for m, p in enumerate(a.bitstreams):
            n, t = b.upload_bitstream(m, p)
            print(f"uploaded {MODELS[m]}: {n} bytes in {t:.1f} s")
            sizes[MODELS[m]] = n
    b.sw_ref(False)
    b.swap(0)
    b.set_filter(2)
    swaps = []
    for c in range(a.cycles):
        for target in (1, 0):
            b.start()                                  # acquisition running during the exchange
            time.sleep(0.5)
            sw = b.swap(target)
            if sw.status:
                raise SystemExit(f"swap to {MODELS[target]} failed: status {sw.status} (bitstreams uploaded?)")
            b.stop()
            exp = d["cnn_logits" if target == 0 else "snn_logits"]
            exact, spk, first = 0, [], None
            for i in range(a.n_check):
                r = b.replay(X[i])
                first = first or r
                exact += tuple(r.logits) == tuple(int(v) for v in exp[i])
                spk.append(sum(r.spikes))
            ident_ok = (target == 0 and max(spk) == 0) or (target == 1 and min(spk) > 0)
            row = {"cycle": c, "to": MODELS[target], "swap_us": us(sw.ticks), "bitstream_bytes": sw.size,
                   "samples_lost": sw.dropped, "first_inference_us": us(first.t_xfer + first.t_infer + first.t_read),
                   "downtime_us": us(sw.ticks) + us(first.t_xfer + first.t_infer + first.t_read),
                   "exact": f"{exact}/{a.n_check}", "identity_ok": bool(ident_ok)}
            swaps.append(row)
            print(f"  -> {MODELS[target]}: swap {row['swap_us'] / 1000:.2f} ms, lost {sw.dropped} samples, "
                  f"exact {row['exact']}, identity {'ok' if ident_ok else 'WRONG'}")
    b.close()
    t = np.array([s["swap_us"] for s in swaps])
    R = {"bitstream_bytes": sizes or {s["to"]: s["bitstream_bytes"] for s in swaps}, "n_swaps": len(swaps),
         "swap_us": {"mean": float(t.mean()), "std": float(t.std(ddof=1)) if len(t) > 1 else 0.0,
                     "min": float(t.min()), "max": float(t.max())},
         "all_exact": all(s["exact"].split("/")[0] == s["exact"].split("/")[1] for s in swaps),
         "all_identity_ok": all(s["identity_ok"] for s in swaps), "swaps": swaps}
    (out / "dfx_test.json").write_text(json.dumps(R, indent=2))
    L = [f"# DFX exchange ({len(swaps)} swaps)", "",
         f"Partial bitstreams: {R['bitstream_bytes']}. Swap time {R['swap_us']['mean'] / 1000:.2f} +- "
         f"{R['swap_us']['std'] / 1000:.2f} ms (min {R['swap_us']['min'] / 1000:.2f}, max {R['swap_us']['max'] / 1000:.2f}). "
         f"All verifications exact: {R['all_exact']}. Hardware identity: {R['all_identity_ok']}.", "",
         "| # | to | swap [ms] | samples lost | first inference [us] | downtime [ms] | exact |", "|---|---|---|---|---|---|---|"]
    for i, s in enumerate(swaps):
        L.append(f"| {i} | {s['to']} | {s['swap_us'] / 1000:.2f} | {s['samples_lost']} | {s['first_inference_us']:.1f} | "
                 f"{s['downtime_us'] / 1000:.2f} | {s['exact']} |")
    (out / "dfx_test.md").write_text("\n".join(L) + "\n")
    print(f"written {out}/dfx_test.json and .md")


if __name__ == "__main__":
    main()
