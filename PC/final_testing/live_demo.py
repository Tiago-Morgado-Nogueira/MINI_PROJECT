"""
live_demo.py - live gesture recognition on the board (task 6: demonstration).

Commands typed in the terminal (then Enter):
  <Enter>   trigger: the board counts 3-2-1-GO, you draw the gesture during the 3 s after GO
  cnn/snn   swap the accelerator (DFX); needs the partial bitstreams (--bitstreams, once per power-up)
  raw/fir/iir  change the filter (the board resets the filter and waits 1 s of warm-up)
  cont N    continuous mode: classify the last 3 s every N samples at 100 Hz (cont 0 = off)
  sw        toggle the ARM software reference (the board then compares HW and SW for every window)
  q         quit
Every RESULT is printed (model, active filter, gesture, sequence number, timestamp, times) and logged
to <out>/live_log.csv. With --plot, the raw and the filtered gyroscope signal are shown live.

  python live_demo.py --port COM10 --model cnn --filter iir [--bitstreams rm_cnn.bin rm_snn.bin] [--plot]
"""
import argparse
import csv
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

from gesture_protocol import CLASSES, FILTERS, MODELS, Board, Event, Result, Swap, Trace, us

CH = ["ax", "ay", "az", "gx", "gy", "gz"]


def stdin_reader(q):
    for line in sys.stdin:
        q.put(line.strip().lower())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True)
    ap.add_argument("--model", default="cnn", choices=["cnn", "snn"])
    ap.add_argument("--filter", default="iir", choices=["raw", "fir", "iir"])
    ap.add_argument("--bitstreams", nargs=2, metavar=("CNN_BIN", "SNN_BIN"))
    ap.add_argument("--plot", action="store_true", help="live plot of raw and filtered signal")
    ap.add_argument("--channel", default="gy", choices=CH, help="channel shown in the plot")
    ap.add_argument("--out", default="results_board")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    b = Board(args.port)
    info, st = b.ping()
    print(f"board: WHO_AM_I 0x{info.who_am_i:02x}, fs {info.fs_hz} Hz, model in the partition: {MODELS[st.model]}, "
          f"bitstreams in DDR: CNN {st.cnn_bit_size} B, SNN {st.snn_bit_size} B, dropped so far {st.dropped_total}")
    if info.who_am_i != 0x6C:
        print("WARNING: IMU not found (WHO_AM_I should be 0x6c) - check the wiring")
    if args.bitstreams:
        for m, p in enumerate(args.bitstreams):
            n, dt = b.upload_bitstream(m, p)
            print(f"uploaded {MODELS[m]} partial bitstream: {n} bytes in {dt:.1f} s")

    def set_model(m):
        s = b.swap(m)
        if s.status:
            print(f"swap to {MODELS[m]} failed (status {s.status}) - upload the bitstreams with --bitstreams")
        else:
            print(f"swapped to {MODELS[m]}: {us(s.ticks) / 1000:.2f} ms (PCAP + decouple), "
                  f"{s.size} B, samples lost during the swap: {s.dropped}")

    want = ["cnn", "snn"].index(args.model)
    if b.status().model != want:
        set_model(want)
    b.set_filter(FILTERS.index({"raw": "raw", "fir": "FIR", "iir": "IIR"}[args.filter]))
    b.start()
    b.trace(args.plot)
    sw_on = False
    print(__doc__.split("\n\n")[1])

    logf = open(out / "live_log.csv", "a", newline="")
    log = csv.writer(logf)
    if logf.tell() == 0:
        log.writerow(["pc_time", "pred_seq", "board_t_us", "start_seq", "model", "filter", "mode", "gesture", "sw_gesture",
                      "status", "n_invalid", "dropped_total", *[f"logit_{c}" for c in CLASSES], "spikes_in", "spikes_l1",
                      "spikes_l2", "t_build_us", "t_xfer_us", "t_infer_us", "t_read_us", "t_sw_us", "t_uart_prev_us"])

    q = queue.Queue()
    threading.Thread(target=stdin_reader, args=(q,), daemon=True).start()

    plot = None
    if args.plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(9, 3.5))
        raw_l, = ax.plot([], [], lw=0.8, alpha=0.6, label="raw")
        flt_l, = ax.plot([], [], lw=1.4, label="filtered")
        ax.set_xlabel("time [s]"); ax.set_ylabel(f"{args.channel} [counts]"); ax.legend(loc="upper left")
        title = ax.set_title("")
        ci = CH.index(args.channel)
        tq, rq, fq = deque(maxlen=600), deque(maxlen=600), deque(maxlen=600)
        marks = []
        plot = (plt, fig, ax, raw_l, flt_l, title, ci, tq, rq, fq, marks)
        last_draw = 0.0

    try:
        while True:
            try:
                cmd = q.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                if cmd == "q":
                    break
                elif cmd == "":
                    b.trigger()
                elif cmd in ("cnn", "snn"):
                    set_model(["cnn", "snn"].index(cmd))
                elif cmd in ("raw", "fir", "iir"):
                    b.set_filter(["raw", "fir", "iir"].index(cmd))
                    print(f"filter -> {cmd.upper()} (1 s warm-up)")
                elif cmd.startswith("cont"):
                    hop = int(cmd.split()[1]) if len(cmd.split()) > 1 else 50
                    b.continuous(hop)
                    print("continuous mode off" if hop == 0 else f"continuous: every {hop} samples ({100 / hop:.1f} predictions/s)")
                elif cmd == "sw":
                    sw_on = not sw_on
                    b.sw_ref(sw_on)
                    print(f"ARM software reference {'on' if sw_on else 'off'}")
                else:
                    print("commands: <Enter> | cnn | snn | raw | fir | iir | cont N | sw | q")

            for f in b.frames():
                if isinstance(f, Event):
                    print("   GO! draw the gesture now (3 s)" if f.kind == 0 else f"   {f.kind} ...", flush=True)
                    if plot:
                        plot[10].append((f.t_us / 1e6, f.kind))
                elif isinstance(f, Result):
                    print(f.line(), flush=True)
                    log.writerow([f"{time.time():.3f}", f.pred, f.t_us, f.start_seq, MODELS[f.model],
                                  FILTERS[f.filter] if f.filter < 3 else "-", f.mode, f.gesture,
                                  CLASSES[f.sw_cls] if f.sw_cls < 5 else "", f.status, f.n_invalid, f.dropped_total,
                                  *f.logits, *f.spikes, *(f"{us(t):.1f}" for t in (f.t_build, f.t_xfer, f.t_infer,
                                                                                   f.t_read, f.t_sw, f.t_uart_prev))])
                    logf.flush()
                    if plot:
                        plot[5].set_text(f"{MODELS[f.model]} / {FILTERS[f.filter] if f.filter < 3 else '-'}: "
                                         f"{f.gesture}  (#{f.pred})")
                elif isinstance(f, Trace) and plot:
                    plot[7].append(f.t_us / 1e6); plot[8].append(f.raw[plot[6]]); plot[9].append(f.filt[plot[6]])
                elif isinstance(f, Swap):
                    pass

            if plot and time.time() - last_draw > 0.1 and len(plot[7]):
                plt, fig, ax, raw_l, flt_l, title, ci, tq, rq, fq, marks = plot
                raw_l.set_data(tq, rq); flt_l.set_data(tq, fq)
                ax.set_xlim(tq[0], max(tq[-1], tq[0] + 1))
                lo, hi = min(min(rq), min(fq)), max(max(rq), max(fq))
                ax.set_ylim(lo - 50, hi + 50)
                for t, k in [m for m in marks if m[0] >= tq[0]]:
                    if k == 0:
                        ax.axvspan(t, t + 3, color="tab:green", alpha=0.08)
                marks[:] = [m for m in marks if m[0] >= tq[0] - 5]
                fig.canvas.draw_idle(); plt.pause(0.001)
                last_draw = time.time()
            elif not plot:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            b.continuous(0); b.stop()
        except Exception:                      # noqa: BLE001
            pass
        logf.close()
        b.close()
        print(f"log: {out / 'live_log.csv'}")


if __name__ == "__main__":
    main()
