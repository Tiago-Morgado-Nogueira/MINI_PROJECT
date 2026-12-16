"""
live_filters.py — shows raw vs FIR vs IIR computed ON THE BOARD, in real time.

Board: app imu_filters (imu_filters_main.c + gesture_filters.c) running.

  python live_filters.py --port COM10                          # live plot of gy
  python live_filters.py --port COM10 --channel ax             # another channel
  python live_filters.py --port COM10 --save board_filt.csv    # also save everything for verify_board_filters.py
  python live_filters.py --port COM10 --duration 30 --no-plot --save board_filt.csv

When the window is closed (or Ctrl+C / --duration reached) it prints:
  samples, lost frames, and the time the FIR and IIR took on the board (mean / max, microseconds).
"""
import argparse
import csv
import statistics
import threading
import time
from collections import deque

from imu_protocol import CHANNELS, FiltSample, FrameParser, Info


def open_board(port, baud):
    import serial
    ser = serial.Serial(port, baud, timeout=0.05)
    time.sleep(0.3)
    ser.reset_input_buffer()
    return ser


def ping(ser, parser, timeout_s=2.0):
    ser.write(b"X")
    time.sleep(0.1)
    ser.reset_input_buffer()
    for _ in range(3):
        ser.write(b"P")
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            for fr in parser.feed(ser.read(64)):
                if isinstance(fr, Info):
                    return fr
    raise RuntimeError("No INFO frame. Is the imu_filters app running and the serial terminal closed?")


class Reader(threading.Thread):
    def __init__(self, ser, parser):
        super().__init__(daemon=True)
        self.ser, self.parser = ser, parser
        self.samples: list[FiltSample] = []
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()

    def run(self):
        while not self.stop_flag.is_set():
            frames = [f for f in self.parser.feed(self.ser.read(512)) if isinstance(f, FiltSample)]
            if frames:
                with self.lock:
                    self.samples.extend(frames)


def summary(samples, parser):
    if not samples:
        print("no samples received")
        return
    seqs = [s.seq for s in samples]
    lost = sum(b - a - 1 for a, b in zip(seqs, seqs[1:]) if b > a + 1)
    fir_us = [s.fir_us for s in samples]
    iir_us = [s.iir_us for s in samples]
    print(f"\n{len(samples)} samples ({(samples[-1].t_us - samples[0].t_us) / 1e6:.1f} s), "
          f"lost(UART)={lost}, missed ticks={sum(s.missed_ticks for s in samples)}, "
          f"I2C errors={sum(s.i2c_error for s in samples)}, checksum errors={parser.checksum_errors}")
    for name, v in (("FIR", fir_us), ("IIR", iir_us)):
        print(f"  {name} on the board (6 channels): mean {statistics.mean(v):.2f} us, "
              f"median {statistics.median(v):.2f} us, max {max(v):.2f} us")


def save(path, samples):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "t_us"] + [f"raw_{c}" for c in CHANNELS] + [f"fir_{c}" for c in CHANNELS]
                   + [f"iir_{c}" for c in CHANNELS] + ["fir_ticks", "iir_ticks", "missed", "i2c_err"])
        for s in samples:
            w.writerow([s.seq, s.t_us, *s.raw, *s.fir, *s.iir, s.fir_ticks, s.iir_ticks, s.missed_ticks, int(s.i2c_error)])
    print(f"saved {len(samples)} samples to {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--channel", default="gy", choices=CHANNELS)
    ap.add_argument("--window", type=float, default=8.0, help="seconds shown in the plot")
    ap.add_argument("--duration", type=float, default=0, help="stop automatically after N seconds (0 = until the window is closed)")
    ap.add_argument("--save", help="CSV file to save raw/FIR/IIR/timing")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    parser = FrameParser()
    ser = open_board(args.port, args.baud)
    info = ping(ser, parser)
    print(f"Board OK: {info.sensor_name}, fs={info.fs_hz} Hz")
    ch = CHANNELS.index(args.channel)
    scale = 1.0 / (info.accel_lsb_per_g if ch < 3 else info.gyro_lsb_per_dps)
    unit = "g" if ch < 3 else "deg/s"

    reader = Reader(ser, parser)
    reader.start()
    ser.write(b"S")
    t0 = time.time()
    try:
        if args.no_plot:
            while not args.duration or time.time() - t0 < args.duration:
                time.sleep(0.2)
        else:
            run_plot(reader, info, ch, scale, unit, args, t0)
    except KeyboardInterrupt:
        pass
    finally:
        ser.write(b"X")
        time.sleep(0.2)
        reader.stop_flag.set()
        reader.join(timeout=1)
        ser.close()

    samples = reader.samples
    summary(samples, parser)
    if args.save:
        save(args.save, samples)


def run_plot(reader, info, ch, scale, unit, args, t0):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    n = int(args.window * info.fs_hz)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    l_raw, = ax.plot([], [], color="0.6", lw=0.8, label="raw (board)")
    l_fir, = ax.plot([], [], lw=1.4, label="FIR (board)")
    l_iir, = ax.plot([], [], lw=1.4, label="IIR (board)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel(f"{CHANNELS[ch]} [{unit}]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    title = ax.set_title("")

    def update(_):
        with reader.lock:
            s = reader.samples[-n:]
        if len(s) < 2:
            return l_raw, l_fir, l_iir, title
        t = [x.t_us / 1e6 for x in s]
        r = [x.raw[ch] * scale for x in s]
        f = [x.fir[ch] * scale for x in s]
        i = [x.iir[ch] * scale for x in s]
        l_raw.set_data(t, r)
        l_fir.set_data(t, f)
        l_iir.set_data(t, i)
        ax.set_xlim(t[0], max(t[-1], t[0] + args.window))
        lo, hi = min(r + f + i), max(r + f + i)
        pad = 0.1 * (hi - lo + 1e-6)
        ax.set_ylim(lo - pad, hi + pad)
        last = s[-1]
        title.set_text(f"board timing: FIR {last.fir_us:.1f} us, IIR {last.iir_us:.1f} us per sample (6 ch)   "
                       f"samples {len(reader.samples)}")
        if args.duration and time.time() - t0 > args.duration:
            plt.close(fig)
        return l_raw, l_fir, l_iir, title

    anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)  # noqa: F841 (keep a reference)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
