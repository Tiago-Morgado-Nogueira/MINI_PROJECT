"""
gesture_protocol.py - PC side of the protocol of firmware/gesture_app/main.c (keep both in sync).

Frames board -> PC:  A5 5A <type> <payload> <checksum = sum(type..payload) & 0xFF>, little-endian.
`Board` wraps the serial port: commands, ACK checking, frame reception. Works with a real COM port
(e.g. COM10) or with the host simulation (socket://localhost:7000).
"""
import struct
import time
from dataclasses import dataclass, field

SYNC = b"\xA5\x5A"
TIMER_HZ = 325_000_000
CLASSES = ["circle", "square", "triangle", "line", "idle"]
MODELS = ["CNN", "SNN"]
FILTERS = ["raw", "FIR", "IIR"]
MODES = ["trigger", "continuous", "replay"]
ACK_CODES = {0: "ok", 1: "bad argument", 2: "bad checksum", 3: "timeout", 4: "not allowed",
             5: "bitstream not uploaded", 6: "PCAP error"}
ST_ACC_TIMEOUT, ST_DROPPED_IN_W, ST_SW_MISMATCH, ST_NO_CLS_VLD = 1, 2, 4, 8

T_INFO, T_TRACE, T_EVENT, T_RESULT, T_SWAP, T_ACK, T_STATUS = 0x02, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09
LEN = {T_INFO: 12, T_TRACE: 46, T_EVENT: 13, T_RESULT: 83, T_SWAP: 18, T_ACK: 6, T_STATUS: 35}
us = lambda ticks: ticks * 1e6 / TIMER_HZ


@dataclass
class Trace:
    seq: int
    t_us: int
    raw: tuple
    filt: tuple
    filter: int
    missed: int
    i2c_error: bool
    i2c_ticks: int
    filter_ticks: int


@dataclass
class Event:
    kind: int          # 3, 2, 1, 0 = GO
    seq: int
    t_us: int


@dataclass
class Result:
    pred: int
    model: int
    filter: int        # 255 for replay (no filter applied on the board)
    mode: int
    cls: int
    sw_cls: int        # 255 if the software reference did not run
    status: int
    n_invalid: int
    start_seq: int
    t_us: int
    logits: tuple
    spikes: tuple
    t_build: int
    t_xfer: int
    t_infer: int
    t_read: int
    t_sw: int
    t_uart_prev: int
    dropped_total: int

    @property
    def gesture(self):
        return CLASSES[self.cls] if 0 <= self.cls < len(CLASSES) else f"?{self.cls}"

    def line(self):
        f = FILTERS[self.filter] if self.filter < 3 else "-"
        sw = "" if self.sw_cls == 255 else f"  sw={CLASSES[self.sw_cls] if self.sw_cls < 5 else self.sw_cls}"
        flags = [n for b, n in [(1, "ACC-TIMEOUT"), (2, f"{self.n_invalid}-SAMPLES-MISSING"), (4, "SW-MISMATCH"),
                                (8, "NO-VLD")] if self.status & b]
        return (f"#{self.pred:4d} t={self.t_us / 1e6:8.2f}s {MODELS[self.model]} {f:3s} {MODES[self.mode]:10s} -> "
                f"{self.gesture:8s} | xfer {us(self.t_xfer):6.1f} us  infer {us(self.t_infer):7.1f} us"
                f"{sw}{'  ' + ' '.join(flags) if flags else ''}")


@dataclass
class Swap:
    target: int
    status: int
    ticks: int
    size: int
    dropped: int


@dataclass
class Ack:
    cmd: str
    code: int


@dataclass
class Status:
    acq_on: int
    trace_on: int
    filter: int
    model: int
    cont_hop: int
    sw_on: int
    seq: int
    dropped_total: int
    i2c_errors: int
    pred_count: int
    cnn_bit_size: int
    snn_bit_size: int


@dataclass
class Info:
    who_am_i: int
    fs_hz: int


def checksum(b: bytes) -> int:
    return sum(b) & 0xFF


def decode(ftype, f):
    if ftype == T_TRACE:
        seq, t = struct.unpack_from("<II", f, 3)
        raw, filt = struct.unpack_from("<6h", f, 11), struct.unpack_from("<6h", f, 23)
        it, ft = struct.unpack_from("<II", f, 37)
        return Trace(seq, t, raw, filt, f[35], f[36] & 0x7F, bool(f[36] & 0x80), it, ft)
    if ftype == T_EVENT:
        k, s, t = struct.unpack_from("<BII", f, 3)
        return Event(k, s, t)
    if ftype == T_RESULT:
        pred, model, flt, mode, cls, sw, st, ninv, start, t = struct.unpack_from("<IBBBBBBBII", f, 3)
        lg = struct.unpack_from("<5i", f, 22)
        sp = struct.unpack_from("<3i", f, 42)
        tb, tx, ti, tr, ts, tu, dr = struct.unpack_from("<7I", f, 54)
        return Result(pred, model, flt, mode, cls, sw, st, ninv, start, t, lg, sp, tb, tx, ti, tr, ts, tu, dr)
    if ftype == T_SWAP:
        tg, st, ticks, size, dr = struct.unpack_from("<BBIII", f, 3)
        return Swap(tg, st, ticks, size, dr)
    if ftype == T_ACK:
        return Ack(chr(f[3]), f[4])
    if ftype == T_STATUS:
        return Status(*struct.unpack_from("<BBBBHBIIIIII", f, 3))
    if ftype == T_INFO:
        return Info(f[3], struct.unpack_from("<H", f, 4)[0])
    return None


class Parser:
    """Incremental frame parser; resynchronises on A5 5A and drops frames with a bad checksum.
    Plain text (the 'D' diagnostics) is collected in self.text."""

    def __init__(self):
        self.buf = bytearray()
        self.checksum_errors = 0
        self.text = bytearray()

    def feed(self, data):
        self.buf.extend(data)
        out = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                keep = 1 if self.buf[-1:] == b"\xA5" else 0
                self.text.extend(self.buf[: len(self.buf) - keep])
                del self.buf[: len(self.buf) - keep]
                return out
            if i:
                self.text.extend(self.buf[:i])
                del self.buf[:i]
            if len(self.buf) < 3:
                return out
            t = self.buf[2]
            if t not in LEN:
                del self.buf[:1]
                continue
            n = LEN[t]
            if len(self.buf) < n:
                return out
            f = bytes(self.buf[:n])
            if checksum(f[2:-1]) != f[-1]:
                self.checksum_errors += 1
                del self.buf[:1]
                continue
            del self.buf[:n]
            out.append(decode(t, f))


class _SocketPort:
    """Minimal stand-in for pyserial with socket://host:port URLs (host simulation of the board)."""

    def __init__(self, url, timeout):
        import socket
        host, port = url[len("socket://"):].rsplit(":", 1)
        self.s = socket.create_connection((host, int(port)))
        self.s.settimeout(timeout)

    @property
    def in_waiting(self):
        import socket
        try:
            return len(self.s.recv(65536, socket.MSG_PEEK | socket.MSG_DONTWAIT))
        except (BlockingIOError, socket.timeout):
            return 0

    def read(self, n):
        import socket
        try:
            return self.s.recv(n)
        except socket.timeout:
            return b""

    def write(self, b):
        self.s.sendall(b)

    def reset_input_buffer(self):
        while self.in_waiting:
            self.read(65536)

    def close(self):
        self.s.close()


class Board:
    def __init__(self, port, baud=921600, timeout=0.02):
        try:
            import serial
            self.ser = serial.serial_for_url(port, baudrate=baud, timeout=timeout)
        except ImportError:
            if not port.startswith("socket://"):
                raise SystemExit("pyserial is missing: pip install pyserial")
            self.ser = _SocketPort(port, timeout)
        self.parser = Parser()
        self.pending = []            # frames received while waiting for something else
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    def read_frames(self):
        n = self.ser.in_waiting
        data = self.ser.read(n if n else 1)
        return self.parser.feed(data) if data else []

    def frames(self):
        """All frames received so far (pending first)."""
        out, self.pending = self.pending + self.read_frames(), []
        return out

    def wait_for(self, kind, timeout=2.0, cond=None):
        """Waits for a frame of class `kind` (a class or tuple) that satisfies cond(frame).
        Frames received meanwhile stay in self.pending (oldest first, capped) for frames()."""
        end = time.time() + timeout
        while time.time() < end:
            frames = self.pending + self.read_frames()
            for i, f in enumerate(frames):
                if isinstance(f, kind) and (cond is None or cond(f)):
                    self.pending = (frames[:i] + frames[i + 1:])[-20000:]
                    return f
            self.pending = frames[-20000:]
        raise TimeoutError(f"no {getattr(kind, '__name__', kind)} frame within {timeout} s")

    def command(self, c, payload=b"", expect_ack=True, timeout=2.0):
        self.ser.write(c.encode() + payload)
        if expect_ack:
            a = self.wait_for(Ack, timeout, lambda f: f.cmd == c)
            if a.code:
                raise RuntimeError(f"command '{c}' refused: {ACK_CODES.get(a.code, a.code)}")
            return a

    def ping(self):
        self.ser.write(b"P")
        info = self.wait_for(Info)
        st = self.wait_for(Status)
        return info, st

    def status(self):
        self.ser.write(b"I")
        return self.wait_for(Status)

    def start(self):            self.command("S")
    def stop(self):             self.command("X")
    def trace(self, on):        self.command("T", bytes([1 if on else 0]))
    def sw_ref(self, on):       self.command("W", bytes([1 if on else 0]))
    def set_filter(self, f):    self.command("F", bytes([f]))
    def trigger(self):          self.command("G")
    def continuous(self, hop):  self.command("C", struct.pack("<H", hop))
    def stall(self, ms):        self.command("K", struct.pack("<H", ms))

    def swap(self, model, timeout=5.0):
        self.ser.write(b"M" + bytes([model]))
        return self.wait_for(Swap, timeout)

    def upload_bitstream(self, model, path, chunk=4096):
        data = open(path, "rb").read()
        if len(data) % 4:
            data += b"\x00" * (4 - len(data) % 4)
        t0 = time.time()
        self.ser.write(b"B" + bytes([model]) + struct.pack("<I", len(data)))
        for i in range(0, len(data), chunk):
            self.ser.write(data[i:i + chunk])
        a = self.wait_for(Ack, 30 + len(data) / 50e3, lambda f: f.cmd == "B")
        if a.code:
            raise RuntimeError(f"bitstream upload refused: {ACK_CODES.get(a.code, a.code)}")
        return len(data), time.time() - t0

    def replay(self, x, corrupt=False, truncate=False, timeout=2.0):
        """x: (150, 6) int16 window. Returns the RESULT (or raises on NACK)."""
        import numpy as np
        b = np.ascontiguousarray(x, dtype="<i2").tobytes()
        ck = checksum(b) ^ (0x5A if corrupt else 0)
        msg = b"R" + b + bytes([ck])
        if truncate:
            msg = msg[: len(msg) // 2]
        self.ser.write(msg)
        f = self.wait_for((Result, Ack), timeout,
                          lambda fr: (isinstance(fr, Result) and fr.mode == 2) or (isinstance(fr, Ack) and fr.cmd == "R"))
        if isinstance(f, Ack):
            raise RuntimeError(f"replay refused: {ACK_CODES.get(f.code, f.code)}")
        return f
