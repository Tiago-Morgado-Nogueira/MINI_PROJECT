"""
export_hls.py — float models (train_models.py .npz) -> fixed point -> HLS headers + test vectors.

For the CNN (base_k3) and the SNN of one filter condition (default: iir, the deployment filter):
  1. chooses every fixed-point format from the data (calibration on the TRAIN split only),
  2. runs a bit-exact INTEGER model of what the accelerator computes (the C++ in ../hls must give
     exactly the same integers - checked by the HLS testbenches with the vectors written here),
  3. measures the effect of quantisation: accuracy (val/test) and agreement with the float model
     on ALL windows, for several weight widths (sweep) -> justifies the chosen widths,
  4. writes  hls/cnn/cnn_weights.h, hls/snn/snn_weights.h, hls/*/tv_*.txt, results/hls_export.md/.json
     and results/fig_quant_sweep.png.

Accelerator input (both models): the int16 window the PS builds = IIR output decimated to 50 Hz,
150 samples x 6 channels (ax ay az gx gy gz), time-major. Same input for both -> fair comparison.

CNN integer data path (all scales are powers of two -> only shifts):
  z   = sat_A(((x - MEAN_c) * INV_c + round) >> SH_c)                  normalisation, Q(FZ)
  c1  = sum w1q * z + b1q          (int32, scale FZ+FW1) -> ReLU -> sum of 3 (avgpool3 * 3)
  p1  = sat_A(round(c1sum >> R1))                                      Q(FA1)
  c2  = sum w2q * p1 + b2q         (w2q = w2/3 folded)  -> ReLU -> sum of 2
  p2  = sat_A(round(c2sum >> R2))                                      Q(FA2)
  out = sum w3q * p2 + b3q         (w3q = w3/2 folded)  -> argmax
SNN integer data path:
  encoder  : per channel ref (counts); UP if x-ref >= TH_c, DOWN if x-ref <= -TH_c (TH_c = theta*std_c)
  LIF      : mem = round(mem*BETA_Q >> 15) + I - spk_prev*THR ; spk = mem > THR   (THR = 1.0 = 2^FS)
             I = bias + sum of the weight columns of the inputs that spiked (no multiplications)
  readout  : every layer-2 spike adds column Wo[:, bin*h2 + j] to 5 accumulators; + L*bo at the end
             (= fc_out(counts / L) * L, same argmax)

  python export_hls.py --data ../dataset --results results --hls ../hls [--cond iir]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import CONFIG, build_dataset, fit_normalization, load_recordings, make_filters
from train_models import DECIM, delta_encode

CLASSES = CONFIG["classes"]
HEADROOM = 1.25            # activations: max seen on train * 1.25 must fit (live data may be larger; saturation after)
BETA_SHIFT = 15


# ============================================================================ helpers
def frac_bits(max_abs, bits):
    """Largest number of fractional bits F such that max_abs * 2^F fits a signed `bits` integer."""
    lim = 2 ** (bits - 1) - 1
    return int(np.floor(np.log2(lim / max(max_abs, 1e-12))))


def quant(a, F, bits=None):
    q = np.round(np.asarray(a, np.float64) * 2.0 ** F).astype(np.int64)
    if bits is not None:
        lim = 2 ** (bits - 1) - 1
        q = np.clip(q, -lim - 1, lim)
    return q


def rshift_round(v, sh):
    """Arithmetic shift right with round-half-up (C: (v + (1 << (sh-1))) >> sh); sh <= 0 -> shift left."""
    sh = np.asarray(sh)
    if np.all(sh > 0):
        return (v + (np.int64(1) << (sh - 1))) >> sh
    if np.all(sh <= 0):
        return v << (-sh)
    raise ValueError("mixed shift signs")


def sat(v, bits):
    lim = 2 ** (bits - 1) - 1
    return np.clip(v, -lim - 1, lim)


def bits_used(max_abs):
    return int(np.ceil(np.log2(max(float(max_abs), 1) + 1))) + 1      # incl. sign


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ============================================================================ CNN
def cnn_float(P, Z):
    """Float forward with pooling as SUMS and the 1/3, 1/2 folded into the next weights (same maths
    as the torch model). Z: (N, T, 6) normalised. Returns logits and the intermediate tensors."""
    x = Z.transpose(0, 2, 1)
    W1, b1 = P["conv1.weight"], P["conv1.bias"]
    W2, b2 = P["conv2.weight"] / 3.0, P["conv2.bias"]
    W3, b3 = P["fc.weight"] / 2.0, P["fc.bias"]

    def conv(x, W, b):
        k = W.shape[2]; p = k // 2; T = x.shape[2]
        xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
        return sum(np.einsum("oc,nct->not", W[:, :, j], xp[:, :, j:j + T]) for j in range(k)) + b[None, :, None]

    N = x.shape[0]
    s1 = np.maximum(conv(x, W1, b1), 0).reshape(N, W1.shape[0], -1, 3).sum(-1)
    s2 = np.maximum(conv(s1, W2, b2), 0).reshape(N, W2.shape[0], -1, 2).sum(-1)
    out = s2.reshape(N, -1) @ W3.T + b3
    return out, {"z": x, "p1": s1, "p2": s2}


def cnn_quantise(P, mean, std, Ztr, wb=8, ab=16):
    """Chooses all formats. Ztr: normalised TRAIN windows (calibration)."""
    _, t = cnn_float(P, Ztr)
    W1, b1 = P["conv1.weight"], P["conv1.bias"]
    W2, b2 = P["conv2.weight"] / 3.0, P["conv2.bias"]
    W3, b3 = P["fc.weight"] / 2.0, P["fc.bias"]
    FZ = frac_bits(np.abs(t["z"]).max() * HEADROOM, ab)
    FA1 = frac_bits(np.abs(t["p1"]).max() * HEADROOM, ab)
    FA2 = frac_bits(np.abs(t["p2"]).max() * HEADROOM, ab)
    FW1, FW2, FW3 = (frac_bits(np.abs(W).max(), wb) for W in (W1, W2, W3))
    # normalisation: (x - MEAN) * INV >> SH  with INV a 16-bit integer  ~=  (x - mean) / std * 2^FZ
    SH = np.array([int(np.floor(np.log2(32767 * s / 2.0 ** FZ))) for s in std])
    INV = np.round(2.0 ** (SH + FZ) / std).astype(np.int64)
    q = dict(wb=wb, ab=ab, FZ=FZ, FA1=FA1, FA2=FA2, FW1=FW1, FW2=FW2, FW3=FW3,
             MEAN=np.round(mean).astype(np.int64), INV=INV, SH=SH,
             W1=quant(W1, FW1, wb), B1=quant(b1, FZ + FW1),
             W2=quant(W2, FW2, wb), B2=quant(b2, FA1 + FW2),
             W3=quant(W3, FW3, wb), B3=quant(b3, FA2 + FW3),
             R1=FZ + FW1 - FA1, R2=FA1 + FW2 - FA2)
    return q


def cnn_int(q, X):
    """Bit-exact integer model of the accelerator. X: int16 windows (N, 150, 6)."""
    ab = q["ab"]
    x = X.astype(np.int64)
    z = sat(rshift_round((x - q["MEAN"]) * q["INV"], q["SH"]), ab).transpose(0, 2, 1)   # (N, 6, T)
    stats = {}

    def conv(a, W, B):
        k = W.shape[2]; p = k // 2; T = a.shape[2]
        ap = np.pad(a, ((0, 0), (0, 0), (p, p)))
        acc = B[None, :, None].copy()
        for j in range(k):
            acc = acc + np.einsum("oc,nct->not", W[:, :, j], ap[:, :, j:j + T])
        return acc

    N = x.shape[0]
    c1 = conv(z, q["W1"], q["B1"]); stats["acc1"] = np.abs(c1).max()
    s1 = np.maximum(c1, 0).reshape(N, c1.shape[1], -1, 3).sum(-1); stats["sum1"] = np.abs(s1).max()
    p1 = sat(rshift_round(s1, q["R1"]), ab)
    c2 = conv(p1, q["W2"], q["B2"]); stats["acc2"] = np.abs(c2).max()
    s2 = np.maximum(c2, 0).reshape(N, c2.shape[1], -1, 2).sum(-1); stats["sum2"] = np.abs(s2).max()
    p2 = sat(rshift_round(s2, q["R2"]), ab)
    out = p2.reshape(N, -1) @ q["W3"].T + q["B3"]; stats["acc3"] = np.abs(out).max()
    stats["sat_z"] = float(np.mean(np.abs(z) >= 2 ** (ab - 1) - 1))
    return out, stats


# ============================================================================ SNN
def snn_float(P, S, n_bins):
    """Float SNN, same equations as train_models.build_snn. S: (N, T, 12) spikes."""
    beta = float(np.ravel(P["beta"])[0])
    W1, b1, W2, b2 = P["fc1.weight"], P["fc1.bias"], P["fc2.weight"], P["fc2.bias"]
    Wo, bo = P["fc_out.weight"], P["fc_out.bias"]
    N, T, _ = S.shape
    L = T // n_bins
    m1 = np.zeros((N, W1.shape[0])); m2 = np.zeros((N, W2.shape[0])); s1 = np.zeros_like(m1); s2 = np.zeros_like(m2)
    counts = np.zeros((N, n_bins, W2.shape[0]))
    mx = 0.0
    for t in range(T):
        m1 = beta * m1 + S[:, t] @ W1.T + b1 - s1
        s1 = (m1 > 1.0).astype(np.float64)
        m2 = beta * m2 + s1 @ W2.T + b2 - s2
        s2 = (m2 > 1.0).astype(np.float64)
        counts[:, min(t // L, n_bins - 1)] += s2
        mx = max(mx, np.abs(m1).max(), np.abs(m2).max())
    return counts.reshape(N, -1) / L @ Wo.T + bo, mx


def snn_quantise(P, std, n_bins, T, wb=16):
    beta = float(np.ravel(P["beta"])[0])
    theta = float(np.ravel(P["theta"])[0])
    W1, b1, W2, b2 = P["fc1.weight"], P["fc1.bias"], P["fc2.weight"], P["fc2.bias"]
    Wo, bo = P["fc_out.weight"], P["fc_out.bias"]
    L = T // n_bins
    FS1 = frac_bits(max(np.abs(W1).max(), np.abs(b1).max(), 1.0), wb)     # threshold 1.0 must be representable
    FS2 = frac_bits(max(np.abs(W2).max(), np.abs(b2).max(), 1.0), wb)
    FO = frac_bits(np.abs(Wo).max(), wb)
    return dict(wb=wb, theta=theta, beta=beta, n_bins=n_bins, L=L,
                TH=np.maximum(1, np.round(theta * std)).astype(np.int64),
                BETA_Q=int(round(beta * 2 ** BETA_SHIFT)),
                FS1=FS1, FS2=FS2, FO=FO, THR1=2 ** FS1, THR2=2 ** FS2,
                W1=quant(W1, FS1, wb), B1=quant(b1, FS1, wb),
                W2=quant(W2, FS2, wb), B2=quant(b2, FS2, wb),
                WO=quant(Wo, FO, wb), BO=quant(bo * L, FO))      # L*bo added once at the end


def snn_encode_int(X, TH):
    """Integer send-on-delta encoder (counts domain). X (N, T, 6) int -> (N, T, 12) {0,1}."""
    x = X.astype(np.int64)
    ref = x[:, 0, :].copy()
    N, T, C = x.shape
    S = np.zeros((N, T, 2 * C), dtype=np.int64)
    for t in range(T):
        d = x[:, t] - ref
        up = d >= TH
        dn = d <= -TH
        ref = ref + TH * up - TH * dn
        S[:, t, :C] = up
        S[:, t, C:] = dn
    return S


def snn_int(q, X):
    """Bit-exact integer model of the SNN accelerator."""
    S = snn_encode_int(X, q["TH"])
    N, T, _ = S.shape
    h1, h2 = q["W1"].shape[0], q["W2"].shape[0]
    m1 = np.zeros((N, h1), np.int64); m2 = np.zeros((N, h2), np.int64)
    s1 = np.zeros_like(m1); s2 = np.zeros_like(m2)
    acc = np.zeros((N, q["WO"].shape[0]), np.int64)
    nspk = np.zeros((N, 3), np.int64)            # input, layer 1, layer 2 spikes per window
    mx = 0
    for t in range(T):
        b = min(t // q["L"], q["n_bins"] - 1)
        m1 = rshift_round(m1 * q["BETA_Q"], BETA_SHIFT) + S[:, t] @ q["W1"].T + q["B1"] - s1 * q["THR1"]
        s1 = (m1 > q["THR1"]).astype(np.int64)
        m2 = rshift_round(m2 * q["BETA_Q"], BETA_SHIFT) + s1 @ q["W2"].T + q["B2"] - s2 * q["THR2"]
        s2 = (m2 > q["THR2"]).astype(np.int64)
        acc += s2 @ q["WO"][:, b * h2:(b + 1) * h2].T
        nspk += np.stack([S[:, t].sum(1), s1.sum(1), s2.sum(1)], 1)
        mx = max(mx, np.abs(m1).max(), np.abs(m2).max())
    acc += q["BO"]
    return acc, {"mem": mx, "acc": np.abs(acc).max(), "spikes": nspk}


# ============================================================================ C header writers
def c_array(name, ctype, a, per_line=16):
    a = np.asarray(a)
    dims = "".join(f"[{d}]" for d in a.shape)
    flat = [str(int(v)) for v in a.ravel()]
    body = ",\n    ".join(", ".join(flat[i:i + per_line]) for i in range(0, len(flat), per_line))
    return f"static const {ctype} {name}{dims} = {{\n    {body}\n}};\n"


def ctype_for(bits):
    return {8: "int8_t", 16: "int16_t", 32: "int32_t"}[min(b for b in (8, 16, 32) if b >= bits)]


def write_cnn_header(q, path, T, cond, accs):
    c1, c2 = q["W1"].shape[0], q["W2"].shape[0]
    acc_bits = max(bits_used(accs[k]) for k in ("acc1", "acc2", "acc3", "sum1", "sum2"))
    acc_t = "int32_t" if acc_bits <= 30 else "int64_t"
    L = [f"// cnn_weights.h - GENERATED by ml/export_hls.py (condition {cond}). Do not edit.",
         "// CNN base_k3: conv(6->16,k3)+ReLU+sum3 -> conv(16->16,k3)+ReLU+sum2 -> FC(400->5)",
         "// avgpool 1/3 and 1/2 are folded into the next layer's weights. All scales are powers of two.",
         "#pragma once", "#include <stdint.h>", "",
         f"#define CNN_T      {T}", "#define CNN_CIN    6", f"#define CNN_C1     {c1}", f"#define CNN_C2     {c2}",
         "#define CNN_K      3", "#define CNN_P1     3", "#define CNN_P2     2",
         f"#define CNN_T1     {T // 3}", f"#define CNN_T2     {T // 6}", f"#define CNN_NF     {c2 * (T // 6)}",
         "#define CNN_NCLS   5", "",
         f"// formats: weights int{q['wb']}, activations int{q['ab']}; Q-fractional bits: z {q['FZ']}, "
         f"w1 {q['FW1']}, p1 {q['FA1']}, w2 {q['FW2']}, p2 {q['FA2']}, w3 {q['FW3']}",
         f"typedef {ctype_for(q['wb'])} cnn_w_t;", f"typedef {ctype_for(q['ab'])} cnn_a_t;",
         f"typedef {acc_t} cnn_acc_t;   // largest |value| on the dataset needs {acc_bits} bits",
         f"#define CNN_AMAX   {2 ** (q['ab'] - 1) - 1}", f"#define CNN_AMIN   {-2 ** (q['ab'] - 1)}",
         f"#define CNN_R1     {q['R1']}   // p1 = round(sum1 >> R1)", f"#define CNN_R2     {q['R2']}   // p2 = round(sum2 >> R2)", "",
         c_array("CNN_MEAN", "int16_t", q["MEAN"]), c_array("CNN_INV", "int16_t", q["INV"]),
         c_array("CNN_SH", "int8_t", q["SH"]),
         c_array("CNN_W1", "cnn_w_t", q["W1"]), c_array("CNN_B1", "int32_t", q["B1"]),
         c_array("CNN_W2", "cnn_w_t", q["W2"]), c_array("CNN_B2", "int32_t", q["B2"]),
         c_array("CNN_W3", "cnn_w_t", q["W3"]), c_array("CNN_B3", "int32_t", q["B3"])]
    path.write_text("\n".join(L))
    return acc_t


def write_snn_header(q, path, T, cond, st):
    h1, n_in = q["W1"].shape
    h2 = q["W2"].shape[0]
    mem_bits = bits_used(max(st["mem"], q["THR1"], q["THR2"]) * 2)
    acc_bits = bits_used(st["acc"])
    L = [f"// snn_weights.h - GENERATED by ml/export_hls.py (condition {cond}). Do not edit.",
         "// SNN: send-on-delta encoder (12 inputs) -> 64 LIF -> 32 LIF -> event-driven binned readout",
         "#pragma once", "#include <stdint.h>", "",
         f"#define SNN_T      {T}", "#define SNN_CIN    6", f"#define SNN_NIN    {n_in}",
         f"#define SNN_H1     {h1}", f"#define SNN_H2     {h2}", f"#define SNN_NBINS  {q['n_bins']}",
         f"#define SNN_L      {q['L']}   // time steps per readout bin", "#define SNN_NCLS   5", "",
         f"// theta = {q['theta']} train-std; beta = {q['beta']} -> BETA_Q / 2^{BETA_SHIFT}",
         f"// weights int{q['wb']}; membrane Q-fractional bits: layer1 {q['FS1']}, layer2 {q['FS2']}; readout {q['FO']}",
         f"typedef {ctype_for(q['wb'])} snn_w_t;",
         f"typedef {'int32_t' if mem_bits <= 31 else 'int64_t'} snn_mem_t;   // largest |membrane| needs {mem_bits} bits",
         f"typedef {'int32_t' if acc_bits <= 31 else 'int64_t'} snn_acc_t;",
         f"#define SNN_BETA_Q  {q['BETA_Q']}", f"#define SNN_BETA_SH {BETA_SHIFT}",
         f"#define SNN_THR1    {q['THR1']}", f"#define SNN_THR2    {q['THR2']}", "",
         c_array("SNN_TH", "int16_t", q["TH"]),
         c_array("SNN_W1", "snn_w_t", q["W1"]), c_array("SNN_B1", "snn_w_t", q["B1"]),
         c_array("SNN_W2", "snn_w_t", q["W2"]), c_array("SNN_B2", "snn_w_t", q["B2"]),
         c_array("SNN_WO", "snn_w_t", q["WO"]), c_array("SNN_BO", "int32_t", q["BO"])]
    path.write_text("\n".join(L))


def write_vectors(path, X, y, logits, extra=None):
    """Text test vectors: N, then per window: 900 inputs (time-major), label, expected class, 5 logits
    [, extra ints]."""
    with open(path, "w") as f:
        f.write(f"{len(X)}\n")
        for i in range(len(X)):
            f.write(" ".join(str(int(v)) for v in X[i].ravel()) + "\n")
            row = [int(y[i]), int(np.argmax(logits[i]))] + [int(v) for v in logits[i]]
            if extra is not None:
                row += [int(v) for v in extra[i]]
            f.write(" ".join(map(str, row)) + "\n")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../dataset")
    ap.add_argument("--results", default="results", help="folder with cnn_<cond>.npz / snn_<cond>.npz")
    ap.add_argument("--hls", default="../hls", help="output: hls/cnn and hls/snn")
    ap.add_argument("--cond", default="iir", choices=["raw", "fir", "iir"])
    ap.add_argument("--cnn-wbits", type=int, default=8)
    ap.add_argument("--snn-wbits", type=int, default=16)
    ap.add_argument("--n-vectors", type=int, default=200, help="windows in the testbench vector files")
    args = ap.parse_args()
    res_dir, hls = Path(args.results), Path(args.hls)
    (hls / "cnn").mkdir(parents=True, exist_ok=True)
    (hls / "snn").mkdir(parents=True, exist_ok=True)

    recs = load_recordings(args.data)
    ds = build_dataset(recs, args.cond, make_filters())
    ds = {s: (X[:, ::DECIM, :].astype(np.int16), y) for s, (X, y) in ds.items()}
    T = ds["train"][0].shape[1]
    Xall = np.concatenate([ds[s][0] for s in ("train", "val", "test")])
    out = {"condition": args.cond, "T": int(T), "cnn": {}, "snn": {}}
    split_idx = {}
    o = 0
    for s in ("train", "val", "test"):
        split_idx[s] = slice(o, o + len(ds[s][1])); o += len(ds[s][1])
    yall = np.concatenate([ds[s][1] for s in ("train", "val", "test")])

    def scores(pred, ref_pred):
        r = {s: float(np.mean(pred[split_idx[s]] == yall[split_idx[s]])) for s in ("val", "test")}
        r["agree_float_all"] = float(np.mean(pred == ref_pred))
        r["n_disagree"] = int(np.sum(pred != ref_pred))
        return r

    # ------------------------------------------------------------------ CNN
    P = load_npz(res_dir / f"cnn_{args.cond}.npz")
    mean, std = P["mean"], P["std"]
    nf = fit_normalization(ds["train"][0])
    if not (np.allclose(nf[0], mean) and np.allclose(nf[1], std)):
        print("WARNING: normalisation in the .npz differs from the one recomputed from the dataset "
              "(different dataset or condition?)")
    Z = (Xall - mean) / std
    fl, _ = cnn_float(P, Z)
    fpred = fl.argmax(1)
    out["cnn"]["float"] = scores(fpred, fpred)
    print(f"CNN float: val {out['cnn']['float']['val'] * 100:.1f}%  test {out['cnn']['float']['test'] * 100:.1f}%")
    sweep = {}
    for wb, ab in [(16, 16), (8, 16), (6, 16), (4, 16), (8, 8)]:
        q = cnn_quantise(P, mean, std, Z[split_idx["train"]], wb, ab)
        lo, st = cnn_int(q, Xall)
        sweep[f"w{wb}a{ab}"] = {**scores(lo.argmax(1), fpred), "acc_bits": bits_used(max(st[k] for k in ("acc1", "acc2", "acc3", "sum1", "sum2")))}
        print(f"  CNN int w{wb:2d}/a{ab:2d}: val {sweep[f'w{wb}a{ab}']['val'] * 100:5.1f}%  test {sweep[f'w{wb}a{ab}']['test'] * 100:5.1f}%"
              f"  agrees with float on {sweep[f'w{wb}a{ab}']['agree_float_all'] * 100:5.1f}% of all {len(yall)} windows")
    out["cnn"]["sweep"] = sweep
    q = cnn_quantise(P, mean, std, Z[split_idx["train"]], args.cnn_wbits, 16)
    assert q["R1"] > 0 and q["R2"] > 0 and np.all(q["SH"] > 0), "C code assumes right shifts > 0"
    lo, st = cnn_int(q, Xall)
    acc_t = write_cnn_header(q, hls / "cnn" / "cnn_weights.h", T, args.cond, st)
    out["cnn"]["chosen"] = {"wbits": args.cnn_wbits, "abits": 16, "acc_t": acc_t,
                            "formats": {k: int(q[k]) for k in ("FZ", "FW1", "FA1", "FW2", "FA2", "FW3", "R1", "R2")},
                            "max_abs": {k: int(v) for k, v in st.items() if k != "sat_z"},
                            **scores(lo.argmax(1), fpred)}
    rng = np.random.default_rng(0)
    sel = np.concatenate([np.arange(split_idx["val"].start, len(yall)),
                          rng.choice(split_idx["train"].stop, max(0, args.n_vectors - (len(yall) - split_idx["val"].start)), replace=False)])
    write_vectors(hls / "cnn" / "tv_cnn.txt", Xall[sel], yall[sel], lo[sel])

    # ------------------------------------------------------------------ SNN
    P = load_npz(res_dir / f"snn_{args.cond}.npz")
    n_bins = P["fc_out.weight"].shape[1] // P["fc2.weight"].shape[0]
    theta = float(np.ravel(P["theta"])[0])
    S = delta_encode((Xall - P["mean"]) / P["std"], theta).astype(np.float64)
    fl, fmx = snn_float(P, S, n_bins)
    fpred = fl.argmax(1)
    out["snn"]["float"] = scores(fpred, fpred)
    print(f"SNN float: val {out['snn']['float']['val'] * 100:.1f}%  test {out['snn']['float']['test'] * 100:.1f}%")
    sweep = {}
    for wb in (16, 12, 8, 6):
        q = snn_quantise(P, P["std"], n_bins, T, wb)
        lo, st = snn_int(q, Xall)
        sweep[f"w{wb}"] = {**scores(lo.argmax(1), fpred), "mem_bits": bits_used(st["mem"])}
        print(f"  SNN int w{wb:2d}: val {sweep[f'w{wb}']['val'] * 100:5.1f}%  test {sweep[f'w{wb}']['test'] * 100:5.1f}%"
              f"  agrees with float on {sweep[f'w{wb}']['agree_float_all'] * 100:5.1f}% of all windows")
    out["snn"]["sweep"] = sweep
    q = snn_quantise(P, P["std"], n_bins, T, args.snn_wbits)
    lo, st = snn_int(q, Xall)
    write_snn_header(q, hls / "snn" / "snn_weights.h", T, args.cond, st)
    sp = st["spikes"]
    out["snn"]["chosen"] = {"wbits": args.snn_wbits, "TH_counts": q["TH"].tolist(), "BETA_Q": q["BETA_Q"],
                            "formats": {k: int(q[k]) for k in ("FS1", "FS2", "FO")},
                            "max_abs_membrane": int(st["mem"]),
                            "spikes_per_window_mean": {"input": float(sp[:, 0].mean()), "layer1": float(sp[:, 1].mean()),
                                                       "layer2": float(sp[:, 2].mean())},
                            "spikes_per_window_max": {"input": int(sp[:, 0].max()), "layer1": int(sp[:, 1].max()),
                                                      "layer2": int(sp[:, 2].max())},
                            **scores(lo.argmax(1), fpred)}
    write_vectors(hls / "snn" / "tv_snn.txt", Xall[sel], yall[sel], lo[sel], extra=sp[sel])

    # ------------------------------------------------------------------ report
    (res_dir / "hls_export.json").write_text(json.dumps(out, indent=2))
    write_report(out, res_dir)
    print(f"\nwritten: {hls / 'cnn'}/cnn_weights.h tv_cnn.txt, {hls / 'snn'}/snn_weights.h tv_snn.txt, "
          f"{res_dir}/hls_export.md fig_quant_sweep.png")


def write_report(out, res_dir):
    c, s = out["cnn"], out["snn"]
    pct = lambda v: f"{v * 100:.1f} %"
    L = [f"# Fixed-point export ({out['condition']})", "",
         "Agreement = % of ALL windows (train+val+test) where the integer model predicts the same class "
         "as the float model; it is more sensitive than accuracy on the 55-57 val/test windows.", "",
         "## CNN", "", "| model | val | test | agrees with float | disagreements | accumulator bits |", "|---|---|---|---|---|---|",
         f"| float | {pct(c['float']['val'])} | {pct(c['float']['test'])} | - | - | - |"]
    for k, v in c["sweep"].items():
        L.append(f"| int {k} | {pct(v['val'])} | {pct(v['test'])} | {pct(v['agree_float_all'])} | {v['n_disagree']} | {v['acc_bits']} |")
    ch = c["chosen"]
    L += ["", f"Chosen: weights int{ch['wbits']}, activations int{ch['abits']}, accumulator {ch['acc_t']}. "
          f"Formats (fractional bits): {ch['formats']}. Largest |values|: {ch['max_abs']}.", "",
          "## SNN", "", "| model | val | test | agrees with float | disagreements | membrane bits |", "|---|---|---|---|---|---|",
          f"| float | {pct(s['float']['val'])} | {pct(s['float']['test'])} | - | - | - |"]
    for k, v in s["sweep"].items():
        L.append(f"| int {k} | {pct(v['val'])} | {pct(v['test'])} | {pct(v['agree_float_all'])} | {v['n_disagree']} | {v['mem_bits']} |")
    ch = s["chosen"]
    L += ["", f"Chosen: weights int{ch['wbits']}. Encoder thresholds (counts): {ch['TH_counts']}, BETA_Q {ch['BETA_Q']}/2^15. "
          f"Formats: {ch['formats']}. Spikes per window (mean): {ch['spikes_per_window_mean']}, max: {ch['spikes_per_window_max']}.", ""]
    (res_dir / "hls_export.md").write_text("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for a, (name, d, keys) in zip(ax, [("CNN (activations int16)", c["sweep"], [k for k in c["sweep"] if k.endswith("a16")]),
                                            ("SNN", s["sweep"], list(s["sweep"]))]):
            bits = [int(k[1:].split("a")[0]) for k in keys]
            a.plot(bits, [d[k]["agree_float_all"] * 100 for k in keys], "o-", label="agreement with float (all windows)")
            a.plot(bits, [d[k]["val"] * 100 for k in keys], "s--", label="val accuracy")
            a.plot(bits, [d[k]["test"] * 100 for k in keys], "^:", label="test accuracy")
            a.set_title(name); a.set_xlabel("weight bits"); a.grid(alpha=.3); a.invert_xaxis()
        ax[0].set_ylabel("%"); ax[0].legend(fontsize=7, loc="lower left")
        fig.tight_layout(); fig.savefig(res_dir / "fig_quant_sweep.png", dpi=150)
    except Exception as e:                       # noqa: BLE001
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
