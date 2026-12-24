"""Replay a WAV file through the platform as if the needle were sending it live:
same speed, same small packets, same processing. Use it to try settings on an
old recording, or to show the platform without the sensor.
"""
import struct
import threading
import time
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from config import REPLAY_PACKET_MS, SAMPLE_RATE


def read_wav(path):
    """(rate, first channel as float in -1..1). Reads 8/16/24/32-bit and float
    WAVs, including files whose header length is wrong (recorder crashed or
    streamed)."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] not in (b"RIFF", b"RF64") or raw[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    fmt, i = None, 12
    while i + 8 <= len(raw):
        kind, size = raw[i:i + 4], struct.unpack("<I", raw[i + 4:i + 8])[0]
        body = i + 8
        if kind == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", raw[body:body + 16])
            if tag == 0xFFFE and size >= 26:             # "extensible" header
                tag = struct.unpack("<H", raw[body + 24:body + 26])[0]
            fmt = (tag, ch, rate, bits)
        elif kind == b"data":
            if fmt is None:
                raise ValueError("damaged WAV file (no format block)")
            tag, ch, rate, bits = fmt
            step = ch * bits // 8
            n = min(size, len(raw) - body)
            data = raw[body:body + n // step * step]
            if tag == 3 and bits in (32, 64):
                x = np.frombuffer(data, f"<f{bits // 8}").astype(float)
            elif tag == 1 and bits == 24:
                b = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
                x = ((b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16) ^ 0x800000) - 0x800000
                x = x / 2.0 ** 23
            elif tag == 1 and bits == 8:
                x = (np.frombuffer(data, np.uint8).astype(float) - 128.0) / 128.0
            elif tag == 1 and bits in (16, 32):
                x = np.frombuffer(data, f"<i{bits // 8}") / 2.0 ** (bits - 1)
            else:
                raise ValueError(f"unsupported WAV type (format {tag}, {bits} bit)")
            return rate, x.reshape(-1, ch)[:, 0]
        i = body + size + (size & 1)
    raise ValueError("damaged WAV file (no sound data)")


def load_for_platform(path, rate=SAMPLE_RATE):
    """The recording at the platform's sample rate, offset removed."""
    fs, x = read_wav(path)
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if x.size == 0:
        raise ValueError("the recording is empty")
    x = x - x.mean()
    if fs != rate:
        g = gcd(int(fs), int(rate))
        x = resample_poly(x, rate // g, fs // g)
    return x.astype(np.float32)


class WavReplay:
    """Feeds a signal into the SignalStore in real time."""

    name = "replay"

    def __init__(self, store, packet_ms=REPLAY_PACKET_MS):
        self._store = store
        self._packet = max(1, int(store.rate * packet_ms / 1000.0))
        self._thread = None
        self._quit = threading.Event()
        self.on_finished = lambda: None     # called from the replay thread

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, signal):
        self.stop()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        args=(signal, self._quit))
        self._thread.start()

    def stop(self):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self, signal, stop):
        t0 = time.monotonic()
        for i in range(0, len(signal), self._packet):
            # a packet can only be sent once its last sample has "happened"
            due = t0 + min(i + self._packet, len(signal)) / self._store.rate
            if stop.wait(max(0.0, due - time.monotonic())):
                return
            self._store.write(signal[i:i + self._packet], self.name)
        self.on_finished()
