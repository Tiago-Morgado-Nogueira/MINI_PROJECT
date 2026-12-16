"""
logger.py — record labelled IMU gesture sessions from the PYNQ-Z2.

One run = one recording = one class, with N cued repetitions.
The recording is continuous (so causal FIR/IIR filters can run over it with
proper state), and the cue times are saved so windows can be cut later.

Usage example:
    python logger.py --port /dev/ttyUSB1 --user u01 --session s01 --label circle --reps 10

Output (never overwritten, numbered automatically):
    data/raw/<user>/<session>/<label>_<NNN>.csv   seq,t_us,ax,ay,az,gx,gy,gz,missed,i2c_err,label,session,rep
                                                  (rep = 0 at rest, k inside the 3-s window of repetition k)
    data/raw/<user>/<session>/<label>_<NNN>.json  metadata, cue positions, loss statistics
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from imu_protocol import CHANNELS, KNOWN_SENSORS, FrameParser, Info, Sample

CLASSES = ["circle", "square", "triangle", "line", "idle"]


def open_board(port, baud):
    import serial  # pyserial; imported here so the rest is testable without it

    ser = serial.Serial(port, baud, timeout=0.05)
    time.sleep(0.3)
    ser.reset_input_buffer()
    return ser


def ping(ser, parser, timeout_s=2.0) -> Info:
    ser.write(b"X")  # make sure the board is not streaming
    time.sleep(0.1)
    ser.reset_input_buffer()
    for attempt in range(3):  # the board may still be initialising the sensor
        ser.write(b"P")
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            for fr in parser.feed(ser.read(64)):
                if isinstance(fr, Info):
                    return fr
    raise RuntimeError("No INFO frame from the board. Check the port, baud rate and that the app is running.")


def next_free_index(folder: Path, label: str) -> int:
    existing = sorted(folder.glob(f"{label}_*.csv"))
    return 1 + max((int(p.stem.split("_")[-1]) for p in existing), default=0)


def record(ser, parser, info: Info, reps, lead_s, period_s, gesture_s, tail_s, beep=True):
    """Streams for lead_s + reps*period_s + tail_s seconds.

    A cue ("GO") is shown every period_s seconds. The seq of the last received
    sample at the moment of each cue is stored, so cue positions are in samples.
    """
    samples: list[Sample] = []
    cues: list[int] = []
    total_s = lead_s + reps * period_s + tail_s
    cue_times = [lead_s + k * period_s for k in range(reps)]
    warned = set()

    ser.write(b"S")
    t0 = time.time()
    next_cue = 0
    while True:
        elapsed = time.time() - t0
        if elapsed >= total_s:
            break
        samples.extend(fr for fr in parser.feed(ser.read(256)) if isinstance(fr, Sample))

        # countdown + cue
        if next_cue < reps:
            dt = cue_times[next_cue] - elapsed
            for k in (3, 2, 1):
                if dt <= k and (next_cue, k) not in warned and dt > k - 1:
                    warned.add((next_cue, k))
                    print(f"  rep {next_cue + 1}/{reps}: {k}...", flush=True)
            if dt <= 0:
                cues.append(samples[-1].seq + 1 if samples else 0)
                print(f"  >>> GO ({gesture_s:.1f} s)" + ("\a" if beep else ""), flush=True)
                next_cue += 1

    ser.write(b"X")
    time.sleep(0.1)
    samples.extend(fr for fr in parser.feed(ser.read(4096)) if isinstance(fr, Sample))
    return samples, cues


def loss_stats(samples: list[Sample]) -> dict:
    seqs = [s.seq for s in samples]
    lost = sum(b - a - 1 for a, b in zip(seqs, seqs[1:]) if b > a + 1)
    return {
        "n_samples": len(samples),
        "lost_frames_uart": lost,  # seq gaps: frames sent by the board but never parsed
        "missed_ticks_sampling": sum(s.missed_ticks for s in samples),  # board was late
        "i2c_errors": sum(s.i2c_error for s in samples),
        "duration_s": (samples[-1].t_us - samples[0].t_us) / 1e6 if len(samples) > 1 else 0.0,
    }


def save(folder: Path, label, idx, samples, cues, info: Info, args, parser: FrameParser):
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{label}_{idx:03d}"
    # rep column: 0 = rest, k = inside the gesture window of repetition k (starts at the cue / "GO").
    # Makes the CSV self-contained: where each repetition starts can be read without the .json.
    g_len = int(round(args.gesture * info.fs_hz))
    rep_of = {}
    for k, cue in enumerate(cues, start=1):
        for q in range(cue, cue + g_len):
            rep_of[q] = k
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "t_us", *CHANNELS, "missed", "i2c_err", "label", "session", "rep"])
        for s in samples:
            w.writerow([s.seq, s.t_us, *s.values, s.missed_ticks, int(s.i2c_error), label, args.session, rep_of.get(s.seq, 0)])

    stats = loss_stats(samples)
    stats["checksum_errors"] = parser.checksum_errors
    meta = {
        "label": label,
        "user": args.user,
        "session": args.session,
        "recording_index": idx,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sensor": info.sensor_name,
        "sensor_placement": args.placement,
        "who_am_i": hex(info.who_am_i),
        "fs_hz": info.fs_hz,
        "accel_range_g": info.accel_range_g,
        "gyro_range_dps": info.gyro_range_dps,
        "accel_lsb_per_g": info.accel_lsb_per_g,
        "gyro_lsb_per_dps": info.gyro_lsb_per_dps,
        "sensor_cfg": info.sensor_cfg,
        "channels": CHANNELS,
        "units_raw": "int16 counts; divide by *_lsb_per_* for g and deg/s",
        "protocol": {
            "reps": args.reps,
            "lead_s": args.lead,
            "period_s": args.period,
            "gesture_s": args.gesture,
            "tail_s": args.tail,
        },
        "cue_seq": cues,  # gesture k is drawn during [cue_seq[k], cue_seq[k] + gesture_s*fs)
        "notes": args.notes,
        "stats": stats,
    }
    with open(stem.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return stem, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--user", required=True, help="anonymous id, e.g. u01")
    ap.add_argument("--session", required=True, help="e.g. s01 (new session = new day/time or re-mounted sensor)")
    ap.add_argument("--label", required=True, choices=CLASSES)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--lead", type=float, default=4.0, help="seconds before the first cue (filter warm-up)")
    ap.add_argument("--period", type=float, default=4.0, help="seconds between cues")
    ap.add_argument("--gesture", type=float, default=2.0, help="time allowed to draw one gesture")
    ap.add_argument("--tail", type=float, default=2.0)
    ap.add_argument("--placement", default="back of right hand, x-axis towards fingers, z-axis out of the hand")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args(argv)

    parser = FrameParser()
    ser = open_board(args.port, args.baud)
    info = ping(ser, parser)
    print(f"Board OK: {info.sensor_name}, WHO_AM_I={info.who_am_i:#04x}, fs={info.fs_hz} Hz, "
          f"+/-{info.accel_range_g} g, +/-{info.gyro_range_dps} dps")
    if info.who_am_i not in KNOWN_SENSORS:
        sys.exit("ERROR: unknown WHO_AM_I (expected 0x6C for the LSM6DSO32). "
                 "Check the wiring (SCL/SDA, CS to 3.3 V, SDO/SA0 to GND) before recording.")

    folder = Path(args.out) / args.user / args.session
    idx = next_free_index(folder, args.label)
    print(f"\nRecording '{args.label}' #{idx:03d}: {args.reps} reps. Keep the hand still until the first GO.\n")
    samples, cues = record(ser, parser, info, args.reps, args.lead, args.period, args.gesture, args.tail)
    ser.close()

    if not samples:
        sys.exit("No samples received.")
    stem, stats = save(folder, args.label, idx, samples, cues, info, args, parser)
    print(f"\nSaved {stem}.csv/.json")
    print(f"  {stats['n_samples']} samples, {stats['duration_s']:.1f} s, "
          f"lost(UART)={stats['lost_frames_uart']}, missed ticks={stats['missed_ticks_sampling']}, "
          f"I2C errors={stats['i2c_errors']}, checksum errors={stats['checksum_errors']}")
    if stats["lost_frames_uart"] or stats["missed_ticks_sampling"] or stats["i2c_errors"]:
        print("  -> data loss detected: note it, or delete this recording and record it again.")


if __name__ == "__main__":
    main()
