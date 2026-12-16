"""
filter_design.py — design, justify and verify the FIR and IIR low-pass filters.

  python filter_design.py --data C:\\vitis\\MINI_PROJECT\\dataset --out results\\filters

Uses ONLY the training sessions (CONFIG["split"]["train"]) to choose/justify the cutoff, so
validation/test data never influence the design.

Writes to --out:
  filter_report.md / .json   numbers for the report (cutoff justification, attenuation, delay,
                             passband distortion, noise reduction on real data, fixed vs float error,
                             IIR stability, Q2.13 vs Q2.29 comparison)
  fig_psd_justification.png  PSD of gesture windows vs rest  -> why this cutoff
  fig_freq_response.png      |H(f)| and group delay, float and fixed point
  fig_traces.png             raw vs FIR vs IIR on real gestures
  fig_psd_filtered.png       PSD raw / FIR / IIR
and to --c-out (default ../firmware/filters):
  filter_coeffs.h            generated coefficients for the C implementation
  filter_test_vectors.txt    input + expected FIR/IIR outputs (bit-exact check of the C code)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from common import (CONFIG, apply_condition, counts_to_physical, design_fir, design_iir,
                    fir_fixed, iir_fixed, load_recordings, make_filters, quantize_sos)

FS = CONFIG["fs"]
CH = CONFIG["channels"]
GESTURE_BAND = (0.3, 5.0)     # Hz: where the gesture shapes live (from the PSD)
NOISE_BAND = (15.0, 50.0)     # Hz: flat part of the spectrum = sensor noise + vibration
WARMUP = int(FS)              # first 1 s of every recording skipped in metrics: filters start from zero
                              # state while gravity is ~8200 counts (start-up transient, not signal)


# ------------------------------------------------------------------ helpers
def welch_psd(x, nperseg=256):
    f, p = signal.welch(x - x.mean(axis=0), fs=FS, nperseg=min(nperseg, len(x)), axis=0)
    return f, p


_trapz = getattr(np, "trapezoid", None) or np.trapz      # numpy >= 2.0 / older numpy


def band_power(f, p, band):
    m = (f >= band[0]) & (f <= band[1])
    return _trapz(p[m], f[m], axis=0)


def segments(recs, kind):
    """Gesture windows (cue .. cue+gesture) or rest windows (between gesture end and next cue)."""
    out = []
    for r in recs:
        for k, c in enumerate(r.cue_idx):
            if kind == "gesture" and r.label != "idle":
                out.append((r, int(c), int(c) + r.gesture_len))
            elif kind == "rest" and k + 1 < len(r.cue_idx) and r.label != "line":
                out.append((r, int(c) + r.gesture_len, int(r.cue_idx[k + 1])))
    return out


def mean_psd(recs, kind, nfft=256):
    acc = None
    n = 0
    for r, a, b in segments(recs, kind):
        x = counts_to_physical(r.counts, r.meta)[a:b]
        if len(x) < 64:
            continue
        f, p = signal.welch(x - x.mean(axis=0), fs=FS, nperseg=min(128, len(x)), nfft=nfft, axis=0)
        acc = p if acc is None else acc + p
        n += 1
    return f, acc / max(n, 1), n


def cumulative_freq(f, p, frac):
    """Frequency below which `frac` of the (AC) power lies, per channel."""
    c = np.cumsum(p, axis=0)
    c /= c[-1]
    return np.array([f[np.searchsorted(c[:, j], frac)] for j in range(p.shape[1])])


def group_delay_sos(sos, freqs):
    gd = np.zeros_like(freqs)
    for row in sos:
        _, g = signal.group_delay((row[:3], row[3:]), w=freqs, fs=FS)
        gd += g
    return gd


# ------------------------------------------------------------------ main analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/filters")
    ap.add_argument("--c-out", default=str(Path(__file__).resolve().parent.parent / "firmware" / "filters"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c_out = Path(args.c_out)
    c_out.mkdir(parents=True, exist_ok=True)

    train = load_recordings(args.data, sessions=CONFIG["split"]["train"])
    if not train:
        raise SystemExit(f"No training recordings ({CONFIG['split']['train']}) found under {args.data}")
    print(f"{len(train)} training recordings ({', '.join(CONFIG['split']['train'])})")
    rep = {"config": {k: CONFIG[k] for k in ("fs", "cutoff_hz", "fir_taps", "iir_order",
                                              "fir_coef_frac", "iir_coef_frac", "iir_state_frac")}}

    # ---------- 1. cutoff justification (training data only)
    f, p_g, n_g = mean_psd(train, "gesture")
    _, p_r, n_r = mean_psd(train, "rest")
    # Gesture windows also contain the sensor noise + hand tremor that the rest windows have.
    # The content that belongs to the GESTURE is the excess over rest: max(P_gesture - P_rest, 0).
    p_ex = np.clip(p_g - p_r, 0, None)
    f90 = cumulative_freq(f, p_ex, 0.90)
    f95 = cumulative_freq(f, p_ex, 0.95)
    f99 = cumulative_freq(f, p_ex, 0.99)
    # raw saturation inside gesture windows (sensor full scale reached?)
    sat_in_gest = sum(int((np.abs(r.counts[a:b].astype(np.int32)) >= 32760).sum()) for r, a, b in segments(train, "gesture"))
    rep["cutoff_justification"] = {
        "n_gesture_windows": n_g, "n_rest_windows": n_r,
        "method": "cumulative power of (gesture PSD - rest PSD), training sessions only",
        "f90_hz": dict(zip(CH, f90.round(2).tolist())),
        "f95_hz": dict(zip(CH, f95.round(2).tolist())),
        "f99_hz": dict(zip(CH, f99.round(2).tolist())),
        "median_f95_hz": float(np.median(f95)),
        "median_f99_hz": float(np.median(f99)),
        "chosen_cutoff_hz": CONFIG["cutoff_hz"],
        "raw_saturated_samples_in_gesture_windows": sat_in_gest,
    }
    print(f"  gesture power (above rest): 95% below {np.median(f95):.1f} Hz, 99% below {np.median(f99):.1f} Hz "
          f"(median over channels); chosen cutoff = {CONFIG['cutoff_hz']} Hz")

    # ---------- 2. designs + fixed point
    filt = make_filters()
    h, sos = filt["fir"], filt["iir"]
    fr = np.linspace(0.01, FS / 2, 2000)
    _, H_fir = signal.freqz(h, worN=fr, fs=FS)
    _, H_iir = signal.sosfreqz(sos, worN=fr, fs=FS)
    h_q = filt["fir_q"] / (1 << CONFIG["fir_coef_frac"])
    _, H_fir_q = signal.freqz(h_q, worN=fr, fs=FS)
    sos_q29 = filt["iir_q"] / (1 << CONFIG["iir_coef_frac"])
    _, H_iir_q = signal.sosfreqz(sos_q29, worN=fr, fs=FS)
    sos_q13 = quantize_sos(sos, frac=13, bits=16) / (1 << 13)    # the "obvious" 16-bit choice, for comparison
    _, H_iir_q13 = signal.sosfreqz(sos_q13, worN=fr, fs=FS)

    def at(H, hz):
        return float(20 * np.log10(np.abs(H[np.argmin(np.abs(fr - hz))]) + 1e-12))

    def f3db(H):
        return float(fr[np.argmax(20 * np.log10(np.abs(H) + 1e-12) < -3.0)])

    pb = fr <= GESTURE_BAND[1]
    gd_iir = np.full_like(fr, np.nan)
    gd_mask = fr <= 25.0
    gd_iir[gd_mask] = group_delay_sos(sos, fr[gd_mask])
    rep["frequency_response"] = {
        "fir": {"taps": len(h), "f_minus3dB_hz": f3db(H_fir),
                "att_dB": {hz: at(H_fir, hz) for hz in (10, 15, 20, 25, 30)},
                "passband_max_dev_dB_0_5Hz": float(np.max(np.abs(20 * np.log10(np.abs(H_fir[pb]))))),
                "delay_samples": (len(h) - 1) / 2, "delay_ms": (len(h) - 1) / 2 / FS * 1000,
                "linear_phase": True},
        "iir": {"order": CONFIG["iir_order"], "sections": len(sos), "f_minus3dB_hz": f3db(H_iir),
                "att_dB": {hz: at(H_iir, hz) for hz in (10, 15, 20, 25, 30)},
                "passband_max_dev_dB_0_5Hz": float(np.max(np.abs(20 * np.log10(np.abs(H_iir[pb]))))),
                "group_delay_ms": {hz: float(gd_iir[np.argmin(np.abs(fr - hz))] / FS * 1000) for hz in (1, 3, 5, 10)},
                "linear_phase": False},
    }

    # ---------- 2b. lecture metrics (Digital Filtering on FPGAs): fp, fs, transition, Rp, As
    FP, FSTOP = GESTURE_BAND[1], NOISE_BAND[0]
    def spec(H):
        mag = 20 * np.log10(np.abs(H) + 1e-12)
        pbm, sbm = fr <= FP, fr >= FSTOP
        return {"passband_edge_fp_hz": FP, "stopband_edge_fs_hz": FSTOP, "transition_bw_hz": FSTOP - FP,
                "passband_ripple_Rp_dB": float(mag[pbm].max() - mag[pbm].min()),
                "stopband_attenuation_As_dB": float(-mag[sbm].max())}
    rep["specification"] = {"fir": spec(H_fir), "iir": spec(H_iir)}

    # guard bits: worst-case accumulator width  Bacc = Bx + Bc + log2(N)  (lecture) and the exact bound
    fq_int = filt["fir_q"].astype(np.int64)
    fir_exact = int(np.ceil(np.log2(32768 * np.abs(fq_int).sum()))) + 1
    nz = int(np.count_nonzero(fq_int))
    sym = bool(np.array_equal(fq_int, fq_int[::-1]))
    iq_int = filt["iir_q"].astype(np.int64)
    # IIR: lecture rule with full-range 32-bit signals (very pessimistic) ...
    iir_rule = 32 + 32 + int(np.ceil(np.log2(5)))
    # ... and the exact bound: the largest value a section input/output can take is
    # max|x| * sum|impulse response up to that point| (l1 norm), with max|x| = 32768 << state_frac
    xmax = 32768 * (1 << CONFIG["iir_state_frac"])
    imp = np.zeros(4000); imp[0] = 1.0
    sig_in, iir_bits = xmax, 0
    sos_f = filt["iir_q"] / (1 << CONFIG["iir_coef_frac"])
    for k in range(len(sos_f)):
        sig_out = xmax * np.abs(signal.sosfilt(sos_f[: k + 1], imp)).sum()
        b = np.abs(iq_int[k, :3]).sum() * sig_in + np.abs(iq_int[k, 4:]).sum() * sig_out
        iir_bits = max(iir_bits, int(np.ceil(np.log2(b))) + 1)
        sig_in = sig_out
    iir_signal_bits = int(np.ceil(np.log2(sig_in))) + 1
    rep["hardware_cost"] = {
        "fir_acc_bits_rule": 16 + CONFIG["fir_coef_frac"] + 1 + int(np.ceil(np.log2(len(fq_int)))),
        "fir_acc_bits_exact_bound": fir_exact,
        "fir_symmetric": sym,
        "fir_multiplies_per_sample_per_channel": len(fq_int),
        "fir_multiplies_using_symmetry": (len(fq_int) + 1) // 2,
        "fir_nonzero_coefficients": nz,
        "iir_multiplies_per_sample_per_channel": 5 * len(iq_int),
        "iir_acc_bits_rule": iir_rule,
        "iir_acc_bits_exact_bound": iir_bits,
        "iir_internal_signal_bits_exact_bound": iir_signal_bits,
        "accumulator_used_bits": 64,
        "clock_cycles_between_samples_at_100MHz": int(100e6 / FS),
    }

    # ---------- 3. fixed-point checks
    def max_pole(sos_):
        return float(max(np.max(np.abs(np.roots(r[3:]))) for r in sos_))

    def resp_err(Hq, H):
        return float(np.max(np.abs(20 * np.log10(np.abs(Hq[pb]) + 1e-12) - 20 * np.log10(np.abs(H[pb]) + 1e-12))))

    rep["fixed_point"] = {
        "fir_coef_format": f"Q1.{CONFIG['fir_coef_frac']} (int16)",
        "fir_dc_gain_quantized": float(h_q.sum()),
        "fir_resp_err_passband_dB": resp_err(H_fir_q, H_fir),
        "iir_coef_format": f"Q2.{CONFIG['iir_coef_frac']} (int32), signals int32 with {CONFIG['iir_state_frac']} extra fractional bits",
        "iir_max_pole_radius_float": max_pole(sos),
        "iir_max_pole_radius_q29": max_pole(sos_q29),
        "iir_max_pole_radius_q13": max_pole(sos_q13),
        "iir_resp_err_passband_dB_q29": resp_err(H_iir_q, H_iir),
        "iir_resp_err_passband_dB_q13": resp_err(H_iir_q13, H_iir),
        "iir_dc_gain_q13": float(np.abs(H_iir_q13[0])),
        "iir_stable_after_quantization": max_pole(sos_q29) < 1.0,
    }

    # fixed point vs float on the real training recordings
    errs = {"fir": [], "iir": []}
    nsat = {"fir": 0, "iir": 0}
    for r in train:
        xf = r.counts.astype(np.float64)
        ref = {"fir": signal.lfilter(h, [1.0], xf, axis=0), "iir": signal.sosfilt(sos, xf, axis=0)}
        for cond in ("fir", "iir"):
            fx = apply_condition(r.counts, cond, filt).astype(np.float64)[WARMUP:]
            rc = ref[cond][WARMUP:]
            sat = np.abs(rc) > 32767          # ideal output does not fit int16 -> saturation, not quantisation
            nsat[cond] += int(sat.sum())
            errs[cond].append((fx - rc)[~sat])
    for cond in ("fir", "iir"):
        e = np.concatenate(errs[cond])
        rep["fixed_point"][f"{cond}_vs_float_max_abs_err_LSB"] = float(np.max(np.abs(e)))
        rep["fixed_point"][f"{cond}_vs_float_rms_err_LSB"] = float(np.sqrt(np.mean(e ** 2)))
        rep["fixed_point"][f"{cond}_saturated_output_samples"] = nsat[cond]
        rep["fixed_point"][f"{cond}_compared_samples"] = int(e.size)

    # ---------- 4. effect on real data: noise removed vs gesture kept
    eff = {c: {"noise_band_dB": [], "gesture_band_kept_pct": []} for c in ("fir", "iir")}
    for r in train:
        _, p0 = welch_psd(r.counts[WARMUP:].astype(np.float64))
        for cond in ("fir", "iir"):
            fq, p1 = welch_psd(apply_condition(r.counts, cond, filt)[WARMUP:].astype(np.float64))
            eff[cond]["noise_band_dB"].append(10 * np.log10(band_power(fq, p1, NOISE_BAND) / band_power(fq, p0, NOISE_BAND)))
            eff[cond]["gesture_band_kept_pct"].append(100 * band_power(fq, p1, GESTURE_BAND) / band_power(fq, p0, GESTURE_BAND))
    rep["effect_on_training_data"] = {
        c: {"noise_band": f"{NOISE_BAND[0]}-{NOISE_BAND[1]} Hz",
            "noise_power_change_dB": dict(zip(CH, np.mean(eff[c]["noise_band_dB"], axis=0).round(1).tolist())),
            "gesture_band": f"{GESTURE_BAND[0]}-{GESTURE_BAND[1]} Hz",
            "gesture_power_kept_pct": dict(zip(CH, np.mean(eff[c]["gesture_band_kept_pct"], axis=0).round(1).tolist()))}
        for c in eff}

    # ---------- 5. C export + bit-exact test vectors
    write_c_header(c_out / "filter_coeffs.h", filt)
    write_test_vectors(c_out / "filter_test_vectors.txt", train[0].counts[:3000], filt)
    print(f"  C header + test vectors written to {c_out}")

    # ---------- 6. report + plots
    (out / "filter_report.json").write_text(json.dumps(rep, indent=2))
    (out / "filter_report.md").write_text(markdown(rep))
    if not args.no_plots:
        plots(out, f, p_g, p_r, fr, H_fir, H_iir, H_fir_q, H_iir_q, H_iir_q13, gd_iir, h, train, filt)
    print(f"  report + figures written to {out}")
    print(markdown(rep))


# ------------------------------------------------------------------ outputs
def write_c_header(path, filt):
    fq = filt["fir_q"].tolist()
    iq = filt["iir_q"].tolist()
    lines = [
        "/* filter_coeffs.h - GENERATED by ml/filter_design.py, do not edit by hand. */",
        "#ifndef FILTER_COEFFS_H", "#define FILTER_COEFFS_H", "#include <stdint.h>", "",
        f"#define FILT_FS_HZ          {int(CONFIG['fs'])}",
        f"#define FILT_CUTOFF_HZ      {CONFIG['cutoff_hz']}",
        f"#define FILT_NCH            6", "",
        f"/* FIR: {len(fq)} taps, Hamming window, coefficients Q1.{CONFIG['fir_coef_frac']} */",
        f"#define FIR_NTAPS           {len(fq)}",
        f"#define FIR_COEF_FRAC       {CONFIG['fir_coef_frac']}",
        "static const int16_t fir_coef[FIR_NTAPS] = {",
        "    " + ", ".join(str(v) for v in fq), "};", "",
        f"/* IIR: Butterworth order {CONFIG['iir_order']}, {len(iq)} Direct-Form-I biquads,",
        f"   coefficients Q2.{CONFIG['iir_coef_frac']} (int32): b0 b1 b2 a1 a2 (a0 = 1) */",
        f"#define IIR_NSEC            {len(iq)}",
        f"#define IIR_COEF_FRAC       {CONFIG['iir_coef_frac']}",
        f"#define IIR_STATE_FRAC      {CONFIG['iir_state_frac']}",
        "static const int32_t iir_coef[IIR_NSEC][5] = {",
    ]
    for b0, b1, b2, _a0, a1, a2 in iq:
        lines.append(f"    {{ {b0}, {b1}, {b2}, {a1}, {a2} }},")
    lines += ["};", "", "#endif", ""]
    path.write_text("\n".join(lines))


def write_test_vectors(path, x, filt):
    yf = fir_fixed(x, filt["fir_q"])
    yi = iir_fixed(x, filt["iir_q"])
    with open(path, "w") as fh:
        fh.write(f"{len(x)}\n")
        for i in range(len(x)):
            fh.write(" ".join(map(str, x[i])) + " | " + " ".join(map(str, yf[i])) + " | " + " ".join(map(str, yi[i])) + "\n")


def markdown(rep):
    cj, fr, fp, ef = rep["cutoff_justification"], rep["frequency_response"], rep["fixed_point"], rep["effect_on_training_data"]
    L = ["# Filter report", "",
         f"Training data only: {cj['n_gesture_windows']} gesture windows, {cj['n_rest_windows']} rest windows.", "",
         "## Cutoff", "",
         "| channel | " + " | ".join(CH) + " |", "|---" * 7 + "|",
         "| 90% of gesture power below (Hz) | " + " | ".join(f"{v:.1f}" for v in cj["f90_hz"].values()) + " |",
         "| 95% of gesture power below (Hz) | " + " | ".join(f"{v:.1f}" for v in cj["f95_hz"].values()) + " |",
         "| 99% of gesture power below (Hz) | " + " | ".join(f"{v:.1f}" for v in cj["f99_hz"].values()) + " |", "",
         f"Gesture power = PSD of gesture windows minus PSD of rest windows (removes noise/tremor that is always there).",
         f"Chosen cutoff: **{cj['chosen_cutoff_hz']} Hz** (median 95% = {cj['median_f95_hz']:.1f} Hz, median 99% = {cj['median_f99_hz']:.1f} Hz).",
         f"Raw samples at sensor full scale inside gesture windows: {cj['raw_saturated_samples_in_gesture_windows']}.", "",
         "## Frequency response", "",
         "| | FIR | IIR |", "|---|---|---|",
         f"| structure | {fr['fir']['taps']} taps, Hamming | Butterworth order {fr['iir']['order']} ({fr['iir']['sections']} biquads) |",
         f"| -3 dB frequency | {fr['fir']['f_minus3dB_hz']:.2f} Hz | {fr['iir']['f_minus3dB_hz']:.2f} Hz |",
         f"| attenuation 15 / 20 / 25 Hz | {fr['fir']['att_dB'][15]:.1f} / {fr['fir']['att_dB'][20]:.1f} / {fr['fir']['att_dB'][25]:.1f} dB"
         f" | {fr['iir']['att_dB'][15]:.1f} / {fr['iir']['att_dB'][20]:.1f} / {fr['iir']['att_dB'][25]:.1f} dB |",
         f"| max passband deviation 0-5 Hz | {fr['fir']['passband_max_dev_dB_0_5Hz']:.2f} dB | {fr['iir']['passband_max_dev_dB_0_5Hz']:.2f} dB |",
         f"| delay | {fr['fir']['delay_samples']:.0f} samples = {fr['fir']['delay_ms']:.0f} ms (constant) |"
         f" {fr['iir']['group_delay_ms'][1]:.0f} ms @1 Hz, {fr['iir']['group_delay_ms'][5]:.0f} ms @5 Hz (frequency dependent) |", "",
         "## Specification view (lecture metrics)", "",
         "| | FIR | IIR |", "|---|---|---|",
         f"| passband edge fp / stopband edge fs | {rep['specification']['fir']['passband_edge_fp_hz']} Hz / {rep['specification']['fir']['stopband_edge_fs_hz']} Hz | same |",
         f"| transition bandwidth | {rep['specification']['fir']['transition_bw_hz']} Hz | same |",
         f"| passband ripple Rp (0-fp) | {rep['specification']['fir']['passband_ripple_Rp_dB']:.2f} dB | {rep['specification']['iir']['passband_ripple_Rp_dB']:.3f} dB |",
         f"| stopband attenuation As (>= fs) | {rep['specification']['fir']['stopband_attenuation_As_dB']:.1f} dB | {rep['specification']['iir']['stopband_attenuation_As_dB']:.1f} dB |",
         f"| multiplies / sample / channel | {rep['hardware_cost']['fir_multiplies_per_sample_per_channel']} "
         f"({rep['hardware_cost']['fir_multiplies_using_symmetry']} with symmetry) | {rep['hardware_cost']['iir_multiplies_per_sample_per_channel']} |",
         f"| accumulator width needed (Bx+Bc+log2 N) | {rep['hardware_cost']['fir_acc_bits_rule']} bits "
         f"(exact bound {rep['hardware_cost']['fir_acc_bits_exact_bound']}) | {rep['hardware_cost']['iir_acc_bits_rule']} bits worst case, "
         f"exact bound {rep['hardware_cost']['iir_acc_bits_exact_bound']} (int64 OK; internal signals <= {rep['hardware_cost']['iir_internal_signal_bits_exact_bound']} bits, int32 OK) |",
         f"| clock cycles between samples @100 MHz | {rep['hardware_cost']['clock_cycles_between_samples_at_100MHz']} | same |", "",
         "## Fixed point", "",
         f"- FIR: {fp['fir_coef_format']}, DC gain after quantisation {fp['fir_dc_gain_quantized']:.5f}, "
         f"max error vs float {fp['fir_vs_float_max_abs_err_LSB']:.2f} LSB (rms {fp['fir_vs_float_rms_err_LSB']:.3f}) over "
         f"{fp['fir_compared_samples']} samples; {fp['fir_saturated_output_samples']} output samples saturated.",
         f"- IIR: {fp['iir_coef_format']}. Max pole radius {fp['iir_max_pole_radius_float']:.5f} (float) -> "
         f"{fp['iir_max_pole_radius_q29']:.5f} (quantised), stable: {fp['iir_stable_after_quantization']}. "
         f"Max error vs float {fp['iir_vs_float_max_abs_err_LSB']:.2f} LSB (rms {fp['iir_vs_float_rms_err_LSB']:.3f}) over "
         f"{fp['iir_compared_samples']} samples; {fp['iir_saturated_output_samples']} output samples saturated "
         f"(IIR overshoot above int16 on a gyro value already at full scale; excluded from the error).",
         f"- Why not 16-bit IIR coefficients (Q2.13)? Pole radius {fp['iir_max_pole_radius_q13']:.5f}, passband error "
         f"{fp['iir_resp_err_passband_dB_q13']:.2f} dB, DC gain {fp['iir_dc_gain_q13']:.3f} (vs {fp['iir_resp_err_passband_dB_q29']:.4f} dB for Q2.29).", "",
         "## Effect on the training recordings", "",
         "| | " + " | ".join(CH) + " |", "|---" * 7 + "|"]
    for c in ("fir", "iir"):
        L.append(f"| {c.upper()} noise {ef[c]['noise_band']} (dB) | " + " | ".join(f"{v:.1f}" for v in ef[c]["noise_power_change_dB"].values()) + " |")
        L.append(f"| {c.upper()} gesture {ef[c]['gesture_band']} kept (%) | " + " | ".join(f"{v:.0f}" for v in ef[c]["gesture_power_kept_pct"].values()) + " |")
    return "\n".join(L) + "\n"


def plots(out, f, p_g, p_r, fr, H_fir, H_iir, H_fir_q, H_iir_q, H_iir_q13, gd_iir, h, train, filt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # PSD justification
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for j, (title, sl) in enumerate([("accelerometer", slice(0, 3)), ("gyroscope", slice(3, 6))]):
        for c in range(sl.start, sl.stop):
            ax[j].semilogy(f, p_g[:, c], label=f"{CH[c]} gesture")
            ax[j].semilogy(f, p_r[:, c], "--", alpha=0.6, label=f"{CH[c]} rest")
        ax[j].axvline(CONFIG["cutoff_hz"], color="k", lw=1)
        ax[j].set_title(f"{title}: gesture vs rest PSD (train)")
        ax[j].set_xlabel("frequency [Hz]")
        ax[j].legend(fontsize=7, ncol=2)
        ax[j].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig_psd_justification.png", dpi=150)
    plt.close(fig)

    # frequency response + group delay
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    db = lambda H: 20 * np.log10(np.abs(H) + 1e-12)
    m20 = fr <= 16          # below the first FIR zero (17.8 Hz), where the phase jumps by pi
    ax[2].plot(fr[m20], np.unwrap(np.angle(H_fir[m20])), label="FIR (linear)")
    ax[2].plot(fr[m20], np.unwrap(np.angle(H_iir[m20])), label="IIR (non-linear)")
    ax[2].axvline(CONFIG["cutoff_hz"], color="k", lw=1)
    ax[2].set_xlabel("frequency [Hz]")
    ax[2].set_ylabel("phase [rad]")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    ax[0].plot(fr, db(H_fir), label="FIR float")
    ax[0].plot(fr, db(H_fir_q), "--", label="FIR Q1.15")
    ax[0].plot(fr, db(H_iir), label="IIR float")
    ax[0].plot(fr, db(H_iir_q), "--", label="IIR Q2.29")
    ax[0].plot(fr, db(H_iir_q13), ":", label="IIR Q2.13 (rejected)")
    ax[0].axvline(CONFIG["cutoff_hz"], color="k", lw=1)
    ax[0].set_ylim(-80, 5)
    ax[0].set_xlabel("frequency [Hz]")
    ax[0].set_ylabel("|H| [dB]")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(fr, np.full_like(fr, (len(h) - 1) / 2 / FS * 1000), label="FIR (linear phase)")
    ax[1].plot(fr, gd_iir / FS * 1000, label="IIR")
    ax[1].set_xlim(0, 20)
    ax[1].set_xlabel("frequency [Hz]")
    ax[1].set_ylabel("group delay [ms]")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_freq_response.png", dpi=150)
    plt.close(fig)

    # traces: one gesture per class, the channel with most motion
    shown = [r for lab in CONFIG["classes"] for r in train if r.label == lab][:: max(1, len(train) // 15)]
    by_lab = {}
    for r in train:
        by_lab.setdefault(r.label, r)
    fig, ax = plt.subplots(len(by_lab), 1, figsize=(10, 2.0 * len(by_lab)), sharex=True)
    for a, (lab, r) in zip(np.atleast_1d(ax), by_lab.items()):
        c0 = int(r.cue_idx[1]) if len(r.cue_idx) > 1 else int(r.cue_idx[0])
        seg = slice(c0 - 50, c0 + r.gesture_len + 50)
        phys = {cond: counts_to_physical(apply_condition(r.counts, cond, filt), r.meta)[seg] for cond in ("raw", "fir", "iir")}
        ch = 3 + int(np.argmax(phys["raw"][:, 3:].std(axis=0)))
        t = (np.arange(seg.start, seg.stop) - c0) / FS
        a.plot(t, phys["raw"][:, ch], color="0.6", lw=0.8, label="raw")
        a.plot(t, phys["fir"][:, ch], lw=1.2, label="FIR")
        a.plot(t, phys["iir"][:, ch], lw=1.2, label="IIR")
        a.axvspan(0, r.gesture_len / FS, color="tab:orange", alpha=0.1)
        a.set_ylabel(f"{lab}\n{CH[ch]} [deg/s]", fontsize=8)
        a.grid(alpha=0.3)
    np.atleast_1d(ax)[0].legend(fontsize=8, ncol=3)
    np.atleast_1d(ax)[-1].set_xlabel("time from cue [s]  (FIR lags by a constant delay, IIR by a smaller, frequency-dependent one)")
    fig.tight_layout()
    fig.savefig(out / "fig_traces.png", dpi=150)
    plt.close(fig)

    # PSD raw / FIR / IIR averaged over training recordings
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    acc = {c: None for c in ("raw", "fir", "iir")}
    for r in train:
        for cond in acc:
            fq, p = welch_psd(counts_to_physical(apply_condition(r.counts, cond, filt), r.meta)[WARMUP:])
            acc[cond] = p if acc[cond] is None else acc[cond] + p
    for j, (title, ch) in enumerate([("ay (accel)", 1), ("gy (gyro)", 4)]):
        for cond, ls in (("raw", "-"), ("fir", "-"), ("iir", "--")):
            ax[j].semilogy(fq, acc[cond][:, ch] / len(train), ls, label=cond.upper())
        ax[j].axvline(CONFIG["cutoff_hz"], color="k", lw=1)
        ax[j].set_title(f"{title}: PSD before / after filtering (train)")
        ax[j].set_xlabel("frequency [Hz]")
        ax[j].legend(fontsize=8)
        ax[j].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig_psd_filtered.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
