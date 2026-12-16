"""
make_replay_set.py - the held-out windows and the outputs the board MUST produce, in one file
(run in WSL, where the dataset and the training code are). The board test (pc/replay_eval.py)
then only needs numpy + pyserial on Windows.

  python make_replay_set.py --data ../dataset --results results/modelos --out ../PC/replay_set_iir.npz

Contents: X (N,150,6) int16 = deployed preprocessing (IIR on the whole recording, causal, fixed point,
decimated to 50 Hz), y labels, split ('val'/'test'), and the bit-exact integer model outputs of the
deployed CNN and SNN (cnn_logits, snn_logits, snn_spikes) - the same numbers as the HLS testbenches.
"""
import argparse

import numpy as np

from common import build_dataset, load_recordings, make_filters
from export_hls import (cnn_float, cnn_int, cnn_quantise, load_npz, snn_int, snn_quantise)
from train_models import DECIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--results", default="results")
    ap.add_argument("--cond", default="iir")
    ap.add_argument("--cnn-wbits", type=int, default=8)
    ap.add_argument("--snn-wbits", type=int, default=16)
    ap.add_argument("--out", default="replay_set_iir.npz")
    a = ap.parse_args()

    ds = build_dataset(load_recordings(a.data), a.cond, make_filters())
    ds = {s: (X[:, ::DECIM, :].astype(np.int16), y) for s, (X, y) in ds.items()}
    Xtr = ds["train"][0]
    X = np.concatenate([ds["val"][0], ds["test"][0]])
    y = np.concatenate([ds["val"][1], ds["test"][1]])
    split = np.array(["val"] * len(ds["val"][1]) + ["test"] * len(ds["test"][1]))

    P = load_npz(f"{a.results}/cnn_{a.cond}.npz")
    q = cnn_quantise(P, P["mean"], P["std"], (Xtr - P["mean"]) / P["std"], a.cnn_wbits, 16)
    cl, _ = cnn_int(q, X)
    fl, _ = cnn_float(P, (X - P["mean"]) / P["std"])

    S = load_npz(f"{a.results}/snn_{a.cond}.npz")
    n_bins = S["fc_out.weight"].shape[1] // S["fc2.weight"].shape[0]
    qs = snn_quantise(S, S["std"], n_bins, X.shape[1], a.snn_wbits)
    sl, st = snn_int(qs, X)

    np.savez_compressed(a.out, X=X, y=y, split=split, cnn_logits=cl.astype(np.int64), cnn_float_cls=fl.argmax(1),
                        snn_logits=sl.astype(np.int64), snn_spikes=st["spikes"].astype(np.int64), condition=a.cond)
    for name, lo in (("CNN", cl), ("SNN", sl)):
        for s in ("val", "test"):
            m = split == s
            print(f"{name} integer model, {s}: {np.mean(lo[m].argmax(1) == y[m]) * 100:.1f} % ({m.sum()} windows)")
    print(f"written {a.out}: {len(y)} windows")


if __name__ == "__main__":
    main()
