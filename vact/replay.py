"""Replay a recording through the platform as if the needle were sending it live:
same speed, same small packets, same processing. Use it to try settings on an
old recording, or to show the platform without the sensor.

    raw_adc.npy   what the board sent (saved by VA). Runs through the complete
                  chain: static, hand force, hum and saturation as if live
    signal.npy    the signal after that chain. The force of the hand is gone, so
                  the clustering can only listen
    any WAV file  a recording from somewhere else (it can only listen, too)

If there is a marks.csv next to a recording saved by VA, the presses of the BOOT button
are replayed, too.
"""
import csv
import os
import struct
import threading
import time
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from config import REPLAY_LOUD, REPLAY_PACKET_MS, SAMPLE_RATE, USB_DECIMATE
from usb_needle import NeedleInput, Piece

N_PACKET = 400                      # samples in one packet of the board
OWN_FILES = ("raw_adc.npy", "signal.npy", "signal.wav", "signal_clean.wav")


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


def _read_npy(path, rate):
    """raw_adc.npy or signal.npy, both saved by VA."""
    x = np.load(path, allow_pickle=False)
    if x.ndim != 1 or x.size < rate // 10:
        raise ValueError("not a VA recording (raw_adc.npy or signal.npy)")
    if x.dtype.kind not in "ui":
        return Piece(np.nan_to_num(x).astype(np.float32))
    needle = NeedleInput()
    late = needle.lag // USB_DECIMATE              # the filters are a little late
    x = np.append(x, np.full(needle.lag, x[-1], x.dtype))
    size = 40 * N_PACKET
    parts = [needle.convert(x[i:i + size]) for i in range(0, x.size, size)]
    return Piece(np.concatenate([p.signal for p in parts])[late:],
                 cut=np.concatenate([p.cut for p in parts])[late:],
                 slow=np.concatenate([p.slow for p in parts])[late:])


def _read_marks(path, rate):
    """The BOOT presses saved next to a recording of VA, as Piece.held."""
    folder, name = os.path.split(str(path))
    table = os.path.join(folder, "marks.csv")
    if name not in OWN_FILES or not os.path.isfile(table):
        return ()
    with open(table, newline="") as f:
        rows = [row[0] for row in csv.reader(f) if row]
    return tuple((int(round(float(t) * rate)), True) for t in rows[1:])


def load_for_platform(path, rate=SAMPLE_RATE):
    """The recording at the platform's sample rate, offset removed."""
    return load_recording(path, rate).signal


def load_recording(path, rate=SAMPLE_RATE):
    """The recording at the platform's sample rate, with everything that is known
    about it: see Piece in usb_needle.py."""
    held = _read_marks(path, rate)
    if str(path).lower().endswith(".npy"):
        return _read_npy(path, rate)._replace(held=held)
    fs, x = read_wav(path)
    x = np.nan_to_num(np.asarray(x, dtype=float))
    if x.size == 0:
        raise ValueError("the recording is empty")
    x = x - x.mean()
    if fs != rate:
        g = gcd(int(fs), int(rate))
        x = resample_poly(x, rate // g, fs // g)
    return Piece(x.astype(np.float32), held=held)


def volume_trim(signal):
    """Recordings from elsewhere can be much louder than the needle board. Their sound
    (not their picture) is turned down by so many dB, so that the gain slider means about
    the same for them."""
    loud = float(np.percentile(np.abs(signal[::7]), 99.9)) if signal.size else 0.0
    return min(0.0, 20.0 * np.log10(REPLAY_LOUD / loud)) if loud > 0.0 else 0.0


class Replay:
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

    def start(self, recording):
        """recording: from load_recording()."""
        self.stop()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        args=(recording, self._quit))
        self._thread.start()

    def stop(self):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self, recording, stop):
        def part(x):
            return None if x is None else x[i:i + self._packet]

        t0, size = time.monotonic(), len(recording.signal)
        for i in range(0, size, self._packet):
            # a packet can only be sent once its last sample has "happened"
            due = t0 + min(i + self._packet, size) / self._store.rate
            if stop.wait(max(0.0, due - time.monotonic())):
                return
            start = self._store.write(
                part(recording.signal), self.name, cut=part(recording.cut),
                slow=part(recording.slow))
            for at, _ in recording.held:
                if start is not None and i <= at < i + self._packet:
                    self._store.add_mark(start + at - i)
        self.on_finished()
