"""
train_models.py — trains and evaluates the 6 configurations: {CNN, SNN} x {raw, FIR, IIR}.

  python train_models.py --data C:\\vitis\\MINI_PROJECT\\dataset --out results\\models --quick    # 1-2 min smoke test
  python train_models.py --data C:\\vitis\\MINI_PROJECT\\dataset --out results\\models            # full run

Needs: torch, snntorch, scikit-learn, matplotlib (+ numpy/scipy from common.py).

Protocol (fixed before looking at any result):
  * split by SESSION: train s01-s03, val s04, test s05 (CONFIG["split"] in common.py)
  * windows are cut from the continuously filtered recordings (causal fixed-point filters =
    exactly what the board computes), then decimated 100 Hz -> 50 Hz (DECIM = 2)
  * normalisation statistics from the TRAIN split only
  * every choice (CNN architecture, SNN encoding threshold, best epoch) is made on VALIDATION
  * TEST (s05) is evaluated once, at the end, for the 6 final models

CNN: 1-D convolutional network over time (6 IMU channels in, 5 classes out).
SNN: spiking MLP trained with snnTorch (LIF neurons, fast-sigmoid surrogate gradient, BPTT), as in
     the SNN guest lecture. Inputs are SPIKES: signed delta (send-on-delta) encoding, one UP and
     one DOWN input neuron per IMU channel (12 inputs), one time step per IMU sample.

Outputs in --out:
  report.md / results.json        all numbers (val + test), per-class precision/recall, costs
  cnn_<cond>.pt, snn_<cond>.pt    trained PyTorch models
  cnn_<cond>.npz, snn_<cond>.npz  weights + normalisation as numpy arrays (input to the HLS export)
  fig_confusion.png               6 confusion matrices (test)
  fig_snn_sweep.png               SNN trade-off: encoding threshold vs accuracy vs spikes
  fig_training_curves.png         validation accuracy per epoch
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from common import CONDITIONS, CONFIG, build_dataset, fit_normalization, load_recordings, make_filters

CLASSES = CONFIG["classes"]
N_CLS = len(CLASSES)
DECIM = 2                      # 100 Hz -> 50 Hz: gesture content is < ~11 Hz, filters cut at 10 Hz
SEED = 42

# CNN architectures compared on validation (answers "how did you end up with this structure?")
CNN_ARCHS = {
    "small":   dict(c1=8,  c2=8,  k1=5, k2=5),
    "base":    dict(c1=16, c2=16, k1=5, k2=5),
    "base_k3": dict(c1=16, c2=16, k1=3, k2=3),
    "wide":    dict(c1=32, c2=32, k1=5, k2=5),
}
CNN_POOL = (3, 2)              # 150 -> 50 -> 25 time steps

SNN_CFG = dict(h1=64, h2=32, beta=0.9, slope=25.0, spike_penalty=1e-5, n_bins=10)
# n_bins: readout over TIME SEGMENTS. A readout that averages over the whole window only sees how many
# spikes occurred, not in which order (beta=0.9 remembers ~0.2 s), so circle/square become identical.
# Each layer-2 spike adds the weight of (neuron, segment) to the 5 outputs: still adds only, no multiply.
SNN_THETAS = [0.1, 0.2, 0.4, 0.8]    # delta-encoding threshold, in units of the channel std (train).
                                     # Max 1 spike/step/direction -> small theta cannot follow fast gestures (slew limit)


# ============================================================================ data
def prepare(recs, condition, filt):
    ds = build_dataset(recs, condition, filt)
    return {s: (X[:, ::DECIM, :], y) for s, (X, y) in ds.items()}


def delta_encode(Z, theta):
    """Signed send-on-delta encoding.
    Z: (N, T, C) normalised signal. For every channel a reference follows the signal in steps of
    theta; when the signal is >= theta above the reference an UP spike is emitted (and the reference
    moves up by theta), when it is >= theta below a DOWN spike. Output (N, T, 2C) uint8:
    channels 0..C-1 = UP, C..2C-1 = DOWN. Integer-friendly: the same loop runs on the board."""
    N, T, C = Z.shape
    ref = Z[:, 0, :].copy()
    S = np.zeros((N, T, 2 * C), dtype=np.uint8)
    for t in range(T):
        d = Z[:, t, :] - ref
        up = d >= theta
        dn = d <= -theta
        ref = ref + theta * up - theta * dn
        S[:, t, :C] = up
        S[:, t, C:] = dn
    return S


def class_weights(y):
    cnt = np.bincount(y, minlength=N_CLS).astype(np.float64)
    w = cnt.sum() / (N_CLS * np.maximum(cnt, 1))
    return w.astype(np.float32)


# ============================================================================ models (torch imported lazily)
def build_cnn(T, c1, c2, k1, k2):
    import torch.nn as nn

    class CNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(6, c1, k1, padding=k1 // 2)
            self.pool1 = nn.AvgPool1d(CNN_POOL[0])
            self.conv2 = nn.Conv1d(c1, c2, k2, padding=k2 // 2)
            self.pool2 = nn.AvgPool1d(CNN_POOL[1])
            self.t_out = T // CNN_POOL[0] // CNN_POOL[1]
            self.fc = nn.Linear(c2 * self.t_out, N_CLS)
            self.relu = nn.ReLU()

        def forward(self, x):                      # x: (B, 6, T)
            x = self.pool1(self.relu(self.conv1(x)))
            x = self.pool2(self.relu(self.conv2(x)))
            return self.fc(x.flatten(1)), None

    return CNN1D()


def build_snn(n_in, h1, h2, beta, slope, n_bins, **_):
    import torch
    import torch.nn as nn
    import snntorch as snn
    from snntorch import surrogate

    class SpikingMLP(nn.Module):
        """fc1 -> LIF -> fc2 -> LIF -> spike counts per time segment -> fc_out (readout, no spikes).
        snn.Leaky: mem[t] = beta*mem[t-1] + I[t] - spk[t-1]*thr ; spk[t] = mem[t] > thr (thr = 1),
        i.e. reset by subtraction, decided by the previous step (the HLS of the lecture does the same).
        Readout: layer-2 spikes are counted in n_bins equal time segments; fc_out maps the
        (n_bins x h2) counts to the classes. Equivalent spiking view: every layer-2 spike adds the
        weight column of its (segment, neuron) to the 5 output accumulators."""
        def __init__(self):
            super().__init__()
            sg = surrogate.fast_sigmoid(slope=slope)
            self.n_bins = n_bins
            self.fc1 = nn.Linear(n_in, h1)
            self.lif1 = snn.Leaky(beta=beta, spike_grad=sg)
            self.fc2 = nn.Linear(h1, h2)
            self.lif2 = snn.Leaky(beta=beta, spike_grad=sg)
            self.fc_out = nn.Linear(h2 * n_bins, N_CLS)

        def forward(self, s):                      # s: (B, T, n_in) float spikes
            B, T = s.shape[0], s.shape[1]
            # explicit zero membranes (works with snnTorch 0.9.x and 1.x; no init_leaky() needed)
            mem1 = torch.zeros(B, self.fc1.out_features, device=s.device)
            mem2 = torch.zeros(B, self.fc2.out_features, device=s.device)
            bin_len = T // self.n_bins
            bins = [0.0] * self.n_bins
            n_spk = torch.zeros(B, device=s.device)
            for t in range(T):
                spk1, mem1 = self.lif1(self.fc1(s[:, t]), mem1)
                spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
                b = min(t // bin_len, self.n_bins - 1)
                bins[b] = bins[b] + spk2
                n_spk = n_spk + spk1.sum(1) + spk2.sum(1)
            counts = torch.stack([x if torch.is_tensor(x) else torch.zeros(B, self.fc2.out_features) for x in bins], 1)
            return self.fc_out(counts.flatten(1) / bin_len), n_spk

    return SpikingMLP()


# ============================================================================ training / evaluation
def to_tensor(X, kind):
    import torch
    if kind == "cnn":
        return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).float()   # (N, 6, T)
    return torch.from_numpy(X.astype(np.float32))                                     # (N, T, 12)


def predict(model, X, bs=128):
    import torch
    model.eval()
    logits, spikes = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lo, sp = model(X[i:i + bs])
            logits.append(lo)
            if sp is not None:
                spikes.append(sp)
    lo = torch.cat(logits).numpy()
    sp = torch.cat(spikes).numpy() if spikes else None
    return lo, sp


def train(model, Xtr, ytr, Xva, yva, epochs, lr, bs, penalty=0.0, label=""):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(ytr)))
    ytr_t = torch.from_numpy(ytr)
    best = (-1.0, None, -1)
    curve = []
    g = torch.Generator().manual_seed(SEED)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        t0 = time.time()
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            logits, n_spk = model(Xtr[idx])
            loss = crit(logits, ytr_t[idx])
            if penalty and n_spk is not None:
                loss = loss + penalty * n_spk.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        lo, _ = predict(model, Xva)
        acc = float((lo.argmax(1) == yva).mean())
        curve.append(acc)
        if acc > best[0]:
            best = (acc, {k: v.clone() for k, v in model.state_dict().items()}, ep)
        print(f"    {label} epoch {ep + 1:3d}/{epochs}  val acc {acc * 100:5.1f}%  ({time.time() - t0:.1f} s)", flush=True)
    model.load_state_dict(best[1])
    return best[0], best[2], curve


def metrics(y, pred):
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(N_CLS), zero_division=0)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(N_CLS), zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion": confusion_matrix(y, pred, labels=range(N_CLS)).tolist(),
    }


def cnn_cost(T, c1, c2, k1, k2):
    t1 = T // CNN_POOL[0]
    t2 = t1 // CNN_POOL[1]
    macs = T * c1 * 6 * k1 + t1 * c2 * c1 * k2 + c2 * t2 * N_CLS
    params = (6 * k1 + 1) * c1 + (c1 * k2 + 1) * c2 + (c2 * t2 + 1) * N_CLS
    return {"params": params, "macs_per_window": macs}


def readout_probe(S_tr, y_tr, S_va, y_va, bins=(1, 3, 5, 10, 15)):
    """Linear classifier on input spike counts summed per time segment (no SNN). Shows how much
    accuracy depends on keeping the temporal ORDER (bins > 1) - the reason for the binned readout."""
    from sklearn.linear_model import LogisticRegression
    out = {}
    T = S_tr.shape[1]
    for nb in bins:
        L = T // nb
        f = lambda S: S[:, :nb * L].reshape(len(S), nb, L, -1).sum(2).reshape(len(S), -1).astype(np.float64)
        ftr, fva = f(S_tr), f(S_va)
        mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
        p = LogisticRegression(max_iter=4000).fit((ftr - mu) / sd, y_tr).predict((fva - mu) / sd)
        out[nb] = float((p == y_va).mean())
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/models")
    ap.add_argument("--quick", action="store_true", help="few epochs, to check that everything runs")
    ap.add_argument("--cnn-epochs", type=int, default=60)
    ap.add_argument("--snn-epochs", type=int, default=40)
    ap.add_argument("--sweep-epochs", type=int, default=20)
    ap.add_argument("--sweep-condition", default="iir", choices=CONDITIONS)
    ap.add_argument("--skip-arch-search", action="store_true")
    ap.add_argument("--only-snn", action="store_true", help="keep the CNN results already in --out/results.json, retrain only the SNNs")
    args = ap.parse_args()
    if args.quick:
        args.cnn_epochs, args.snn_epochs, args.sweep_epochs = 2, 1, 1

    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"protocol": {"split": CONFIG["split"], "window_samples_100Hz": CONFIG["window"], "decimation": DECIM,
                        "train_shifts": CONFIG["train_shifts"], "classes": CLASSES, "seed": SEED, "quick": args.quick},
           "cnn": {}, "snn": {}}

    recs = load_recordings(args.data)
    filt = make_filters()
    data, norm = {}, {}
    for cond in CONDITIONS:
        data[cond] = prepare(recs, cond, filt)
        norm[cond] = fit_normalization(data[cond]["train"][0])     # train only
        n = {s: len(v[1]) for s, v in data[cond].items()}
        print(f"[{cond}] windows: {n}")
    T = data["raw"]["train"][0].shape[1]
    res["protocol"]["T_after_decimation"] = int(T)
    res["protocol"]["n_windows"] = {s: int(len(v[1])) for s, v in data["raw"].items()}
    res["protocol"]["class_counts_train"] = np.bincount(data["raw"]["train"][1], minlength=N_CLS).tolist()

    def cnn_xy(cond, split):
        X, y = data[cond][split]
        m, s = norm[cond]
        return to_tensor((X - m) / s, "cnn"), y

    curves = {}
    final = {}
    prev = None
    if args.only_snn:
        prev = json.loads((out / "results.json").read_text())
        for k in ("cnn", "cnn_arch", "cnn_arch_search"):
            if k in prev:
                res[k] = prev[k]
        print("Reusing CNN results from", out / "results.json")

    # ---------------------------------------------------------------- CNN architecture search (val)
    arch_name = res.get("cnn_arch", {}).get("name", "base")
    if not args.skip_arch_search and not args.only_snn:
        print("\n=== CNN architecture search (validation accuracy) ===")
        table = {}
        for name, a in CNN_ARCHS.items():
            accs = []
            for cond in CONDITIONS:
                Xtr, ytr = cnn_xy(cond, "train")
                Xva, yva = cnn_xy(cond, "val")
                torch.manual_seed(SEED)
                m = build_cnn(T, **a)
                acc, _, _ = train(m, Xtr, ytr, Xva, yva, max(1, args.cnn_epochs // 2), 1e-3, 64, label=f"{name}/{cond}")
                accs.append(acc)
            table[name] = {"val_acc": dict(zip(CONDITIONS, accs)), "mean_val_acc": float(np.mean(accs)), **cnn_cost(T, **a)}
        # best mean validation accuracy; ties -> fewer MACs
        arch_name = max(table, key=lambda k: (round(table[k]["mean_val_acc"], 3), -table[k]["macs_per_window"]))
        res["cnn_arch_search"] = table
        print(f"  chosen CNN architecture: {arch_name}")
    if not args.only_snn:
        res["cnn_arch"] = {"name": arch_name, **CNN_ARCHS[arch_name], "pool": CNN_POOL}

    # ---------------------------------------------------------------- final CNNs
    if not args.only_snn:
        print(f"\n=== CNN ({arch_name}) ===")
    for cond in ([] if args.only_snn else CONDITIONS):
        Xtr, ytr = cnn_xy(cond, "train")
        Xva, yva = cnn_xy(cond, "val")
        torch.manual_seed(SEED)
        m = build_cnn(T, **CNN_ARCHS[arch_name])
        best_acc, best_ep, curve = train(m, Xtr, ytr, Xva, yva, args.cnn_epochs, 1e-3, 64, label=f"cnn/{cond}")
        curves[f"cnn_{cond}"] = curve
        final[("cnn", cond)] = m
        res["cnn"][cond] = {"val_acc": best_acc, "best_epoch": best_ep + 1, **cnn_cost(T, **CNN_ARCHS[arch_name])}
        torch.save(m.state_dict(), out / f"cnn_{cond}.pt")
        np.savez(out / f"cnn_{cond}.npz", mean=norm[cond][0], std=norm[cond][1],
                 **{k: v.numpy() for k, v in m.state_dict().items()})

    # ---------------------------------------------------------------- SNN encoding sweep (val)
    def snn_xy(cond, split, theta):
        X, y = data[cond][split]
        m, s = norm[cond]
        S = delta_encode((X - m) / s, theta)
        return to_tensor(S, "snn"), y, S

    print(f"\n=== Readout check: linear classifier on input spikes per time segment ({args.sweep_condition}, theta=0.4, val) ===")
    _, ytr_p, Str_p = snn_xy(args.sweep_condition, "train", 0.4)
    _, yva_p, Sva_p = snn_xy(args.sweep_condition, "val", 0.4)
    probe = readout_probe(Str_p, ytr_p, Sva_p, yva_p)
    res["snn_readout_probe"] = {"condition": args.sweep_condition, "theta": 0.4, "val_acc_by_n_segments": {str(k): v for k, v in probe.items()}}
    for k, v in probe.items():
        print(f"  {k:2d} segment(s): val acc {v * 100:.1f}%")

    print(f"\n=== SNN encoding-threshold sweep on '{args.sweep_condition}' (validation) ===")
    sweep = {}
    for th in SNN_THETAS:
        Xtr, ytr, Str = snn_xy(args.sweep_condition, "train", th)
        Xva, yva, Sva = snn_xy(args.sweep_condition, "val", th)
        torch.manual_seed(SEED)
        m = build_snn(12, **SNN_CFG)
        acc, _, _ = train(m, Xtr, ytr, Xva, yva, args.sweep_epochs, 2e-3, 32, SNN_CFG["spike_penalty"], label=f"theta={th}")
        _, hid = predict(m, Xva)
        sweep[th] = {"val_acc": acc,
                     "input_spikes_per_window": float(Sva.reshape(len(Sva), -1).sum(1).mean()),
                     "input_spike_rate": float(Sva.mean()),
                     "hidden_spikes_per_window": float(hid.mean())}
        print(f"  theta={th}: val acc {acc * 100:.1f}%, input spikes/window {sweep[th]['input_spikes_per_window']:.0f}, "
              f"hidden spikes/window {sweep[th]['hidden_spikes_per_window']:.0f}")
    # best validation accuracy; ties -> fewer input spikes (cheaper on hardware)
    theta = max(sweep, key=lambda k: (round(sweep[k]["val_acc"], 3), -sweep[k]["input_spikes_per_window"]))
    res["snn_sweep"] = {"condition": args.sweep_condition, "epochs": args.sweep_epochs,
                        "results": {str(k): v for k, v in sweep.items()}, "chosen_theta": theta}
    res["snn_cfg"] = {**SNN_CFG, "n_in": 12, "theta": theta, "encoding": "signed send-on-delta, UP/DOWN per channel"}
    print(f"  chosen theta: {theta}")

    # ---------------------------------------------------------------- final SNNs
    print("\n=== SNN ===")
    snn_test_inputs = {}
    for cond in CONDITIONS:
        Xtr, ytr, _ = snn_xy(cond, "train", theta)
        Xva, yva, _ = snn_xy(cond, "val", theta)
        torch.manual_seed(SEED)
        m = build_snn(12, **SNN_CFG)
        best_acc, best_ep, curve = train(m, Xtr, ytr, Xva, yva, args.snn_epochs, 2e-3, 32, SNN_CFG["spike_penalty"], label=f"snn/{cond}")
        curves[f"snn_{cond}"] = curve
        final[("snn", cond)] = m
        res["snn"][cond] = {"val_acc": best_acc, "best_epoch": best_ep + 1,
                            "params": (12 + 1) * SNN_CFG["h1"] + (SNN_CFG["h1"] + 1) * SNN_CFG["h2"]
                                      + (SNN_CFG["h2"] * SNN_CFG["n_bins"] + 1) * N_CLS}
        torch.save(m.state_dict(), out / f"snn_{cond}.pt")
        np.savez(out / f"snn_{cond}.npz", mean=norm[cond][0], std=norm[cond][1], theta=theta,
                 beta=SNN_CFG["beta"], **{k: v.numpy() for k, v in m.state_dict().items()})
        snn_test_inputs[cond] = snn_xy(cond, "test", theta)

    # ---------------------------------------------------------------- TEST, once, for the 6 final models
    print("\n=== TEST (s05), evaluated once ===")
    for cond in CONDITIONS:
        if ("cnn", cond) in final:
            Xte, yte = cnn_xy(cond, "test")
            lo, _ = predict(final[("cnn", cond)], Xte)
            res["cnn"][cond]["test"] = metrics(yte, lo.argmax(1))
        Xte, yte, Ste = snn_test_inputs[cond]
        lo, hid = predict(final[("snn", cond)], Xte)
        r = metrics(yte, lo.argmax(1))
        r["input_spikes_per_window"] = float(Ste.reshape(len(Ste), -1).sum(1).mean())
        r["hidden_spikes_per_window"] = float(hid.mean())
        r["synaptic_ops_per_window"] = float(r["input_spikes_per_window"] * SNN_CFG["h1"]
                                             + r["hidden_spikes_per_window"] * max(SNN_CFG["h2"], N_CLS))  # upper bound
        res["snn"][cond]["test"] = r
        print(f"  {cond:>3}:  CNN test acc {res['cnn'][cond]['test']['accuracy'] * 100:5.1f}%   "
              f"SNN test acc {r['accuracy'] * 100:5.1f}%")

    res["val_curves"] = {**(prev or {}).get("val_curves", {}), **curves}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "report.md").write_text(report(res))
    plots(out, res, res["val_curves"])
    print(report(res))
    print(f"\nEverything written to {out}")


# ============================================================================ outputs
def report(res):
    L = ["# CNN vs SNN — 6 configurations", "",
         f"Split by session: train {res['protocol']['split']['train']}, val {res['protocol']['split']['val']}, "
         f"test {res['protocol']['split']['test']}. Windows: {res['protocol']['n_windows']} "
         f"(train includes start-time shifts {res['protocol']['train_shifts'][0]}..{res['protocol']['train_shifts'][-1]} samples). "
         f"Window 3 s, decimated to {res['protocol']['T_after_decimation']} samples (50 Hz).", ""]
    if "cnn_arch_search" in res:
        L += ["## CNN architecture search (validation accuracy)", "",
              "| arch | " + " | ".join(CONDITIONS) + " | mean | params | MACs/window |", "|---" * (len(CONDITIONS) + 4) + "|"]
        for k, v in res["cnn_arch_search"].items():
            L.append(f"| {k} | " + " | ".join(f"{v['val_acc'][c] * 100:.1f}" for c in CONDITIONS)
                     + f" | {v['mean_val_acc'] * 100:.1f} | {v['params']} | {v['macs_per_window']} |")
        L += ["", f"Chosen: **{res['cnn_arch']['name']}** {res['cnn_arch']}", ""]
    if "snn_readout_probe" in res:
        pr = res["snn_readout_probe"]
        L += ["## Why the SNN reads out per time segment", "",
              f"Linear classifier on input spike counts ({pr['condition']}, theta {pr['theta']}, validation): "
              + ", ".join(f"{k} segment(s) -> {v * 100:.1f} %" for k, v in pr["val_acc_by_n_segments"].items())
              + ". Summing over the whole window loses the order of the movement (circle ~ square).", ""]
    sw = res["snn_sweep"]
    L += [f"## SNN trade-off: delta-encoding threshold (on {sw['condition']}, validation)", "",
          "| theta [std] | val acc | input spikes/window | input spike rate | hidden spikes/window |", "|---|---|---|---|---|"]
    for k, v in sw["results"].items():
        L.append(f"| {k} | {v['val_acc'] * 100:.1f} % | {v['input_spikes_per_window']:.0f} | {v['input_spike_rate'] * 100:.2f} % | {v['hidden_spikes_per_window']:.0f} |")
    L += ["", f"Chosen theta: **{sw['chosen_theta']}**. SNN: {res['snn_cfg']}", "",
          "## Results (test = s05, evaluated once)", "",
          "| model | filter | val acc | test acc | test macro-F1 | params | cost per window |", "|---|---|---|---|---|---|---|"]
    for cond in CONDITIONS:
        c = res["cnn"][cond]
        L.append(f"| CNN | {cond} | {c['val_acc'] * 100:.1f} % | {c['test']['accuracy'] * 100:.1f} % | {c['test']['macro_f1']:.3f} | "
                 f"{c['params']} | {c['macs_per_window']} MACs |")
    for cond in CONDITIONS:
        s = res["snn"][cond]
        L.append(f"| SNN | {cond} | {s['val_acc'] * 100:.1f} % | {s['test']['accuracy'] * 100:.1f} % | {s['test']['macro_f1']:.3f} | "
                 f"{s['params']} | {s['test']['input_spikes_per_window']:.0f} input + {s['test']['hidden_spikes_per_window']:.0f} hidden spikes |")
    L += ["", "## Per-class recall on test", "", "| model | filter | " + " | ".join(CLASSES) + " |", "|---" * (N_CLS + 2) + "|"]
    for kind in ("cnn", "snn"):
        for cond in CONDITIONS:
            pc = res[kind][cond]["test"]["per_class"]
            L.append(f"| {kind.upper()} | {cond} | " + " | ".join(f"{pc[c]['recall'] * 100:.0f}" for c in CLASSES) + " |")
    return "\n".join(L) + "\n"


def plots(out, res, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for i, kind in enumerate(("cnn", "snn")):
        for j, cond in enumerate(CONDITIONS):
            cm = np.array(res[kind][cond]["test"]["confusion"])
            a = ax[i, j]
            a.imshow(cm, cmap="Blues")
            for r in range(N_CLS):
                for c in range(N_CLS):
                    a.text(c, r, cm[r, c], ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black")
            a.set_xticks(range(N_CLS), CLASSES, rotation=45, fontsize=8)
            a.set_yticks(range(N_CLS), CLASSES, fontsize=8)
            a.set_title(f"{kind.upper()} / {cond}: test acc {res[kind][cond]['test']['accuracy'] * 100:.1f} %", fontsize=9)
            a.set_xlabel("predicted", fontsize=8)
            a.set_ylabel("true", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_confusion.png", dpi=150)
    plt.close(fig)

    sw = res["snn_sweep"]["results"]
    th = [float(k) for k in sw]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.semilogx(th, [sw[k]["val_acc"] * 100 for k in sw], "o-", color="tab:blue")
    ax1.set_xlabel("delta-encoding threshold theta [train std]")
    ax1.set_ylabel("validation accuracy [%]", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.semilogx(th, [sw[k]["input_spikes_per_window"] for k in sw], "s--", color="tab:orange", label="input")
    ax2.semilogx(th, [sw[k]["hidden_spikes_per_window"] for k in sw], "^--", color="tab:green", label="hidden")
    ax2.set_ylabel("spikes per window")
    ax2.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig_snn_sweep.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, v in curves.items():
        ax.plot(np.arange(1, len(v) + 1), np.array(v) * 100, label=k)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy [%]")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_training_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
