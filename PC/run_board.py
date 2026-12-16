"""
run_board.py — PC interface for the ZYNQ PS+PL+DFX Gesture Recognition firmware.

Close the Vitis Serial Monitor before running (only one program can open COM10).

Examples:
  python run_board.py --port COM10 live
  python run_board.py --port COM10 replay --n 50
"""
import argparse
import msvcrt
import struct
import sys
import time
from pathlib import Path

import serial

SYNC = b"\xA5\x5A"
TYPE_INFO = 0x02
TYPE_PRED = 0x04
TYPE_DFX = 0x05

INFO_LEN = 12
PRED_LEN = 68
DFX_LEN = 16

TIMER_HZ = 325_000_000.0
CLASSES = ["circle", "square", "triangle", "line", "idle"]
FILTERS = ["RAW", "FIR", "IIR"]
MODELS = ["CNN", "SNN"]


def read_frame(ser: serial.Serial, expected_type: int, timeout_s: float = 3.0):
    t0 = time.time()
    buf = bytearray()
    while time.time() - t0 < timeout_s:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf.extend(chunk)
        while len(buf) >= 3:
            idx = buf.find(SYNC)
            if idx < 0:
                del buf[:-1]
                break
            if idx > 0:
                del buf[:idx]
            if len(buf) < 3:
                break
            ftype = buf[2]
            flen = {TYPE_INFO: INFO_LEN, TYPE_PRED: PRED_LEN, TYPE_DFX: DFX_LEN}.get(ftype)
            if flen is None:
                del buf[:2]
                continue
            if len(buf) < flen:
                break
            frame = bytes(buf[:flen])
            del buf[:flen]
            if (sum(frame[2:-1]) & 0xFF) != frame[-1]:
                continue
            if ftype == expected_type:
                return frame
    return None


def decode_pred(frame: bytes) -> dict:
    seq, t_us, model_id, filt_id, pred_cls = struct.unpack_from("<IIBBB", frame, 3)
    logits = struct.unpack_from("<5i", frame, 14)
    spikes = struct.unpack_from("<3i", frame, 34)
    filt_t, wr_t, inf_t, rd_t, uart_t, flags = struct.unpack_from("<5IB", frame, 46)
    us = 1e6 / TIMER_HZ
    return {
        "seq": seq,
        "t_s": t_us * 1e-6,
        "model": MODELS[model_id] if model_id < 2 else f"M{model_id}",
        "filter": FILTERS[filt_id] if filt_id < 3 else f"F{filt_id}",
        "cls": pred_cls,
        "label": CLASSES[pred_cls] if pred_cls < 5 else f"cls{pred_cls}",
        "logits": logits,
        "spikes": spikes,
        "filt_us": filt_t * us,
        "write_us": wr_t * us,
        "infer_us": inf_t * us,
        "read_us": rd_t * us,
        "uart_us": uart_t * us,
        "flags": flags,
    }


def decode_dfx(frame: bytes) -> dict:
    model_id, ok, _, _, rec_ticks, bit_bytes = struct.unpack_from("<BBBBII", frame, 3)
    return {
        "model": MODELS[model_id] if model_id < 2 else f"M{model_id}",
        "ok": bool(ok),
        "reconfig_ms": rec_ticks * 1e3 / TIMER_HZ,
        "bit_bytes": bit_bytes,
    }


def switch_dfx(ser: serial.Serial, target: str) -> dict:
    cmd = b"C" if target.upper() == "CNN" else b"N"
    ser.reset_input_buffer()
    ser.write(cmd)
    frame = read_frame(ser, TYPE_DFX, timeout_s=5.0)
    if frame is None:
        raise RuntimeError(f"Timeout waiting for DFX response ({target})")
    return decode_dfx(frame)


def run_live(ser: serial.Serial, filt: str):
    fcmd = {"raw": b"0", "fir": b"1", "iir": b"2"}[filt]
    ser.reset_input_buffer()
    ser.write(b"P")
    info = read_frame(ser, TYPE_INFO, timeout_s=2.0)
    if info:
        who = info[3]
        print(f"Connected: WHO_AM_I=0x{who:02X}")

    ser.write(fcmd)
    ser.write(b"S")
    print("Live prediction started (0.5 s rate). Keys: [c]=CNN [n]=SNN [0]=RAW [1]=FIR [2]=IIR [q]=Quit")

    try:
        while True:
            if msvcrt.kbhit():
                ch = msvcrt.getch().decode("ascii", errors="ignore").lower()
                if ch == "q":
                    break
                elif ch in ("c", "n"):
                    ser.write(b"X")
                    time.sleep(0.05)
                    d = switch_dfx(ser, "CNN" if ch == "c" else "SNN")
                    print(f"\n>>> DFX -> {d['model']} | ok={d['ok']} | reconfig={d['reconfig_ms']:.2f} ms ({d['bit_bytes']} B) <<<")
                    ser.write(b"S")
                elif ch in ("0", "1", "2"):
                    ser.write(ch.encode("ascii"))
                    print(f"\n>>> Filter -> {FILTERS[int(ch)]} <<<")

            frame = read_frame(ser, TYPE_PRED, timeout_s=0.2)
            if frame:
                p = decode_pred(frame)
                spk = f" spk={p['spikes']}" if p["model"] == "SNN" else ""
                print(
                    f"[{p['t_s']:6.2f}s] {p['model']} | {p['filter']:3s} | "
                    f"pred={p['label']:8s} | infer={p['infer_us']:6.1f}us "
                    f"xfer={p['write_us']+p['read_us']:5.1f}us filt={p['filt_us']:4.1f}us"
                    f"{spk} | flags=0x{p['flags']:02X}"
                )
    finally:
        ser.write(b"X")
        print("\nStopped.")


def load_tv(path: Path, limit: int):
    lines = path.read_text().splitlines()
    n = min(int(lines[0].strip()), limit) if limit > 0 else int(lines[0].strip())
    vecs = []
    for i in range(n):
        x = [int(v) for v in lines[1 + 2 * i].split()]
        exp = [int(v) for v in lines[2 + 2 * i].split()]
        vecs.append((x, exp))
    return vecs


def replay_model(ser: serial.Serial, model_name: str, tv_path: Path, limit: int, do_switch: bool = True):
    if do_switch:
        d = switch_dfx(ser, model_name)
        print(f"\n=== DFX -> {d['model']} (ok={d['ok']}, reconfig={d['reconfig_ms']:.2f} ms, {d['bit_bytes']} B) ===")
    else:
        print(f"\n=== Testing {model_name} (already loaded) ===")
    vecs = load_tv(tv_path, limit)
    matches = 0
    logit_matches = 0
    infers, xfers = [], []

    for idx, (x, exp) in enumerate(vecs):
        exp_cls = exp[1]
        exp_logits = tuple(exp[2:7])
        payload = struct.pack("<900h", *x)
        ser.reset_input_buffer()
        ser.write(b"R")
        ser.write(payload)
        frame = read_frame(ser, TYPE_PRED, timeout_s=3.0)
        if frame is None:
            print(f"  [{idx}] TIMEOUT")
            continue
        p = decode_pred(frame)
        if p["cls"] == exp_cls:
            matches += 1
        if p["logits"] == exp_logits:
            logit_matches += 1
        infers.append(p["infer_us"])
        xfers.append(p["write_us"] + p["read_us"])

    n = len(vecs)
    print(f"  Windows tested : {n}")
    print(f"  Class agreement: {matches}/{n} ({100.0*matches/n:.1f}%)")
    print(f"  Bit-exact logit: {logit_matches}/{n} ({100.0*logit_matches/n:.1f}%)")
    if infers:
        print(f"  PL infer time  : mean={sum(infers)/len(infers):.2f} us (min={min(infers):.2f}, max={max(infers):.2f})")
        print(f"  AXI-Lite xfer  : mean={sum(xfers)/len(xfers):.2f} us")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM10")
    ap.add_argument("--baud", type=int, default=115200)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("live")
    p_live.add_argument("--filter", choices=["raw", "fir", "iir"], default="iir")

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--n", type=int, default=50, help="Number of test vectors per model (0=all 200)")
    args = ap.parse_args()

    with serial.Serial(args.port, args.baud, timeout=0.05) as ser:
        ser.write(b"X")
        time.sleep(0.1)
        ser.reset_input_buffer()

        if args.cmd == "live":
            run_live(ser, args.filter)
        elif args.cmd == "replay":
            ser.write(b"P")
            info = read_frame(ser, TYPE_INFO, timeout_s=2.0)
            if info is None:
                raise RuntimeError("Board did not respond to Ping ('P'). Make sure the app is running in Vitis!")
            print(f"Board alive: WHO_AM_I=0x{info[3]:02X}, state=0x{info[10]:02X}")
            hls_dir = Path(__file__).resolve().parent.parent / "HLS"
            replay_model(ser, "CNN", hls_dir / "cnn" / "tv_cnn.txt", args.n, do_switch=False)
            replay_model(ser, "SNN", hls_dir / "snn" / "tv_snn.txt", args.n, do_switch=True)
            # Demonstrate CNN -> SNN -> CNN full DFX cycle
            d_back = switch_dfx(ser, "CNN")
            print(f"\n=== DFX -> {d_back['model']} (ok={d_back['ok']}, reconfig={d_back['reconfig_ms']:.2f} ms) ===")


if __name__ == "__main__":
    main()
