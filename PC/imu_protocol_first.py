"""
imu_protocol.py — frame format shared with firmware/imu_stream_main.c

Keep this file and the firmware in sync. Everything is little-endian.
"""
import struct
from dataclasses import dataclass

SYNC = b"\xA5\x5A"
TYPE_SAMPLE = 0x01
TYPE_INFO = 0x02
SAMPLE_LEN = 25
INFO_LEN = 12
FLAG_I2C_ERROR = 0x80

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]


@dataclass
class Sample:
    seq: int
    t_us: int
    values: tuple  # ax, ay, az, gx, gy, gz (raw int16 counts)
    missed_ticks: int
    i2c_error: bool


# Sensitivities from the datasheets (LSB per g / LSB per deg/s), keyed by full scale.
LSM6DSO32_WHO_AM_I = 0x6C
MPU6050_WHO_AM_I = 0x68
_LSM6DSO32_ACC_MG_PER_LSB = {4: 0.122, 8: 0.244, 16: 0.488, 32: 0.976}
_LSM6DSO32_GYR_MDPS_PER_LSB = {125: 4.375, 250: 8.75, 500: 17.50, 1000: 35.0, 2000: 70.0}
KNOWN_SENSORS = {LSM6DSO32_WHO_AM_I: "LSM6DSO32", MPU6050_WHO_AM_I: "MPU-6050"}


@dataclass
class Info:
    who_am_i: int
    fs_hz: int
    accel_range_g: int
    gyro_range_dps: int
    sensor_cfg: int  # LSM6DSO32: ODR code; MPU-6050: DLPF_CFG

    @property
    def sensor_name(self) -> str:
        return KNOWN_SENSORS.get(self.who_am_i, f"unknown (WHO_AM_I={self.who_am_i:#04x})")

    @property
    def accel_lsb_per_g(self) -> float:
        if self.who_am_i == LSM6DSO32_WHO_AM_I:
            return 1000.0 / _LSM6DSO32_ACC_MG_PER_LSB[self.accel_range_g]
        return 32768.0 / self.accel_range_g

    @property
    def gyro_lsb_per_dps(self) -> float:
        if self.who_am_i == LSM6DSO32_WHO_AM_I:
            return 1000.0 / _LSM6DSO32_GYR_MDPS_PER_LSB[self.gyro_range_dps]
        return 32768.0 / self.gyro_range_dps


def _checksum(body: bytes) -> int:
    return sum(body) & 0xFF


class FrameParser:
    """Incremental parser: feed() raw bytes, get decoded frames back.

    Resynchronises on the 0xA5 0x5A header and drops frames with a bad
    checksum (counted in self.checksum_errors) instead of guessing.
    """

    def __init__(self):
        self.buf = bytearray()
        self.checksum_errors = 0
        self.discarded_bytes = 0

    def feed(self, data: bytes):
        self.buf.extend(data)
        out = []
        while True:
            idx = self.buf.find(SYNC)
            if idx < 0:
                # keep a trailing 0xA5 in case the 0x5A arrives in the next chunk
                keep = 1 if self.buf[-1:] == b"\xA5" else 0
                self.discarded_bytes += len(self.buf) - keep
                del self.buf[: len(self.buf) - keep]
                break
            if idx > 0:
                self.discarded_bytes += idx
                del self.buf[:idx]
            if len(self.buf) < 3:
                break
            ftype = self.buf[2]
            if ftype == TYPE_SAMPLE:
                flen = SAMPLE_LEN
            elif ftype == TYPE_INFO:
                flen = INFO_LEN
            else:  # not a real header, skip the sync byte and search again
                self.discarded_bytes += 1
                del self.buf[:1]
                continue
            if len(self.buf) < flen:
                break
            frame = bytes(self.buf[:flen])
            if _checksum(frame[2:-1]) != frame[-1]:
                self.checksum_errors += 1
                self.discarded_bytes += 1
                del self.buf[:1]  # resync from the next byte
                continue
            del self.buf[:flen]
            out.append(self._decode(ftype, frame))
        return out

    @staticmethod
    def _decode(ftype, f: bytes):
        if ftype == TYPE_SAMPLE:
            seq, t_us = struct.unpack_from("<II", f, 3)
            values = struct.unpack_from("<6h", f, 11)
            flags = f[23]
            return Sample(seq, t_us, values, flags & 0x7F, bool(flags & FLAG_I2C_ERROR))
        who, fs, arange, grange, dlpf = struct.unpack_from("<BHBHB", f, 3)
        return Info(who, fs, arange, grange, dlpf)


# ---- encoders (used by tests and by a replay/fake board) ----
def encode_sample(seq, t_us, values, missed=0, i2c_error=False) -> bytes:
    flags = min(missed, 127) | (FLAG_I2C_ERROR if i2c_error else 0)
    body = bytes([TYPE_SAMPLE]) + struct.pack("<II6hB", seq, t_us, *values, flags)
    return SYNC + body + bytes([_checksum(body)])


def encode_info(who=0x6C, fs=100, arange=4, grange=500, cfg=5) -> bytes:
    body = bytes([TYPE_INFO]) + struct.pack("<BHBHBB", who, fs, arange, grange, cfg, 0)
    return SYNC + body + bytes([_checksum(body)])
