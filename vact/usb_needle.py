"""The needle sensor on the USB cable (ESP32-S3 with needle_usb_v6.ino).

What the board does: it samples the piezo at 80 000 samples/s and sends them in
frames of 400 samples (5 ms). It only sends while the PC says "hello" about
once a second. Every 2 s it also sends one text line with its factory ADC
calibration (ADC code -> millivolts).

    frame:  uint16 length | "NDL1" | uint32 seq | uint32 fs | uint8 fmt
            | uint8 channels | uint8 trig (bit 0 = BOOT button held)
            | uint8 ADC-overflow counter | 400 x uint16 ADC codes

What this file does with it:

    FrameParser   bytes from the cable  -> frames + text lines
    NeedleInput   ADC codes -> lost frames filled in -> no static of the
                  converter (static_filter.py) -> platform sample rate
                  (SAMPLE_RATE) -> millivolts -> no hand force, no hum, no
                  tones of machines (tone_filter.py).
                  The signal WITH the hand force is kept, too (`slow`): the
                  clustering feels with it whether the needle touches something.
                  Marks the moments when the converter was at its limit
    NeedleUsb     thread: opens the port, says hello, reconnects if the cable
                  was unplugged, writes the result into the SignalStore

The BOOT button sets a MARK: press it when the needle enters a new layer, and
the moment is drawn in the timeline and saved with the recording.
"""
import os
import re
import struct
import threading
import time
from typing import NamedTuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from config import (MAINS_HZ, SAMPLE_RATE, TONE_FIND, TONES_HZ, USB_DECIMATE,
                    USB_FULL_SCALE_MV, USB_HIGHPASS_HZ, USB_HIGHPASS_ORDER,
                    USB_PORT, USB_SAMPLE_RATE)
from hum_filter import HumFilter
from static_filter import StaticFilter
from tone_filter import ToneFilter

MAGIC = b"NDL1"
HEADER = struct.Struct("<4sIIBBBB")            # after the uint16 length
ADC_MAX = 4095
ESPRESSIF_VID = 0x303A                         # USB vendor number of the ESP32


# ----------------------------------------------------------------------
#  Bytes -> frames
# ----------------------------------------------------------------------
class FrameParser:
    """Finds frames in the byte stream and collects the text in between. The
    magic word cannot occur inside the samples (12-bit codes), so it is a safe
    anchor even after lost bytes."""

    def __init__(self):
        self._buf = bytearray()
        self._text = bytearray()
        self.lines = []                  # finished text lines, newest last

    def feed(self, data):
        """Returns a list of (seq, fs, button, overflows, codes)."""
        buf, frames = self._buf, []
        buf += data
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                # keep a possible beginning of a frame at the end of the buffer
                keep = 5
                self._add_text(buf[:-keep])
                del buf[:-keep]
                break
            if i < 2:                    # magic without its length: skip it
                del buf[:i + len(MAGIC)]
                continue
            length = struct.unpack_from("<H", buf, i - 2)[0]
            if length < HEADER.size or length > 4096 or (length & 1):
                del buf[:i + len(MAGIC)]
                continue
            if len(buf) < i + length:
                self._add_text(buf[:i - 2])
                del buf[:i - 2]
                break                    # frame not complete yet
            body = bytes(buf[i:i + length])
            if MAGIC in body[4:]:        # bytes were lost inside this frame
                del buf[:i + len(MAGIC)]
                continue
            self._add_text(buf[:i - 2])
            del buf[:i + length]
            _, seq, fs, fmt, channels, trig, overflows = HEADER.unpack_from(body)
            if fmt == 1 and channels == 1:
                codes = np.frombuffer(body, "<u2", offset=HEADER.size)
                frames.append((seq, fs, bool(trig & 1), overflows, codes))
        return frames

    def _add_text(self, data):
        self._text += data
        while b"\n" in self._text:
            line, _, rest = self._text.partition(b"\n")
            self._text = bytearray(rest)
            text = line.decode("ascii", "ignore").strip()
            if text:
                self.lines = (self.lines + [text])[-20:]
        del self._text[:-1000]


# ----------------------------------------------------------------------
#  Frames -> clean signal
# ----------------------------------------------------------------------
class Piece(NamedTuple):
    """A piece of the signal and what is known about it. Everything covers the
    same time. None = not known (recordings that do not come from the board)."""
    signal: np.ndarray             # what the platform works with, +-1.0
    raw: np.ndarray = None         # the untouched ADC codes
    held: list = ()                # [(position, BOOT button held?), ...]
    cut: np.ndarray = None         # True = the converter was at its limit
    slow: np.ndarray = None        # the signal before hand force and hum were
    #                                taken out (see needle_force.py)


class NeedleInput:
    """Turns ADC codes into the signal the platform works with: +-1.0 equals
    +-USB_FULL_SCALE_MV, at SAMPLE_RATE."""

    MAX_FILL = 100               # fill gaps up to 0.5 s; longer = a new start
    SETTLE_SEC = 0.5             # the filters need this long after a start

    def __init__(self):
        self.calibration = None          # millivolts at codes 0, 256 ... 4095
        self._static = StaticFilter()
        self.lag = self._static.lag      # the signal is so many codes late
        self._sos = butter(USB_HIGHPASS_ORDER, USB_HIGHPASS_HZ, "hp",
                           fs=SAMPLE_RATE, output="sos")
        self._hum = HumFilter(SAMPLE_RATE, MAINS_HZ) if MAINS_HZ else None
        self._tones = ToneFilter(SAMPLE_RATE) if TONES_HZ or TONE_FIND else None
        self.restart()

    def restart(self):
        self._static.restart()
        self._late = None                # codes whose signal is not ready yet
        self._phase = 0
        self._zi = None
        if self._hum:
            self._hum.restart()
        if self._tones:
            self._tones.restart()
        self._seq = self._overflows = None
        self._last_code = 0
        self._settle = int(self.SETTLE_SEC * SAMPLE_RATE)
        self.lost = 0                    # frames that never arrived
        self.clipped = 0.0               # share of samples at the ADC limits

    @property
    def steps_fit(self):
        """Does STATIC_STEPS belong to this board? None = not known yet."""
        return self._static.steps_fit

    def set_calibration(self, line):
        """Read "cal=0,97,..." from the board's text line."""
        found = re.search(r"cal=([\d,]+)", line)
        if found:
            values = [float(v) for v in found.group(1).split(",") if v]
            if len(values) == 17 and values[-1] > values[0]:
                self.calibration = np.array(values)

    def _millivolts(self, codes):
        if self.calibration is None:
            return codes * (3100.0 / ADC_MAX)
        at = np.r_[np.arange(16) * 256, ADC_MAX]
        return np.interp(codes, at, self.calibration)

    def process(self, frames):
        """Frames in, a Piece out. Lost frames are filled in, so that the time
        stays right."""
        parts = []
        for seq, _, button, overflows, codes in frames:
            if self._overflows is not None:          # the board itself was late
                self.lost += (overflows - self._overflows) % 256
            self._overflows = overflows
            missing = 0 if self._seq is None else (seq - self._seq - 1) % 2 ** 32
            if missing > self.MAX_FILL:              # board or stream restarted
                missing = 0
            elif missing:
                self.lost += missing
                before = parts[-1][0][-1] if parts else self._last_code
                parts.append((np.linspace(before, codes[0], missing * codes.size)
                              .astype(np.uint16), False))
            self._seq = seq
            parts.append((codes, button))
            self._last_code = codes[-1]
        if not parts:
            return Piece(np.zeros(0, np.float32), np.zeros(0, np.uint16), [],
                         np.zeros(0, bool), np.zeros(0, np.float32))
        raw = np.concatenate([p[0] for p in parts])
        limit = (raw <= 2) | (raw >= ADC_MAX - 2)
        self.clipped += 0.1 * (float(limit.mean()) - self.clipped)
        first = np.cumsum([self.lag] + [p[0].size for p in parts[:-1]])
        held = [(int(f / USB_DECIMATE), p[1]) for f, p in zip(first, parts)]
        new = self.convert(raw)
        drop = min(self._settle, new.signal.size)    # still settling: drop it
        self._settle -= drop
        return Piece(new.signal[drop:], new.raw[drop * USB_DECIMATE:],
                     [(at - drop, down) for at, down in held if at >= drop],
                     new.cut[drop:], new.slow[drop:])

    def convert(self, raw):
        """ADC codes in, a Piece out. It ends `lag` codes before the newest one.
        Also used to replay a saved raw_adc.npy exactly as if it came from the
        board."""
        signal, slow = self._clean(self._static.process(raw))
        if self._late is None:
            self._late = np.full(self.lag, raw[0], raw.dtype)
        both = np.concatenate([self._late, raw])
        self._late, raw = both[raw.size:], both[:raw.size]
        limit = (raw <= 2) | (raw >= ADC_MAX - 2)
        limit = np.append(limit, np.zeros(-limit.size % USB_DECIMATE, bool))
        limit = limit.reshape(-1, USB_DECIMATE).any(axis=1)
        return Piece(signal, raw, (), np.resize(limit, signal.size), slow)

    def _clean(self, codes):
        """Codes without static -> keep every USB_DECIMATE-th one. Returns them
        without and with hand force and hum."""
        y = self._millivolts(codes[self._phase::USB_DECIMATE])
        self._phase = (self._phase - codes.size) % USB_DECIMATE
        slow = (y / USB_FULL_SCALE_MV).astype(np.float32)
        if y.size == 0:
            return slow, slow
        if self._zi is None:                         # start without a "thump"
            self._zi = sosfilt_zi(self._sos) * y[0]
        y, self._zi = sosfilt(self._sos, y, zi=self._zi)
        if self._hum:
            y = self._hum.process(y)
        if self._tones:
            y = self._tones.process(y)
        return (y / USB_FULL_SCALE_MV).astype(np.float32), slow


# ----------------------------------------------------------------------
#  The USB port
# ----------------------------------------------------------------------
def list_ports():
    """[(port, description, is it an ESP32?)], ESP32 boards first."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    ports = [(p.device, p.description or "", p.vid == ESPRESSIF_VID)
             for p in lp.comports() if p.vid is not None]      # USB ports only
    return sorted(ports, key=lambda p: (not p[2], p[0]))


def _choose_port(wanted):
    """The wanted port, or else the first ESP32 that is plugged in."""
    ports = list_ports()
    if wanted and (os.path.exists(wanted) or wanted in [p[0] for p in ports]):
        return wanted
    return next((p[0] for p in ports if p[2]), None)


class NeedleUsb:
    """Reads the needle board in a background thread.

    on_status(kind, text) is called (from that thread) whenever the state
    changes; kind is one of "off", "busy", "streaming", "problem"."""

    HELLO_SEC = 1.0
    name = "usb"

    def __init__(self, store):
        self._store = store
        self._thread = None
        self._quit = threading.Event()
        self.on_status = lambda kind, text: None
        self._said = None
        self.input = NeedleInput()
        self._error = None               # last error line from the board

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, port=None):
        """port=None: USB_PORT from config.py, or find the board by itself."""
        self.stop()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        args=(port or USB_PORT, self._quit))
        self._thread.start()

    def stop(self):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._say("off", "Not connected")

    def _say(self, kind, text):
        if (kind, text) != self._said:
            self._said = (kind, text)
            self.on_status(kind, text)

    # --- thread ---------------------------------------------------------------
    def _run(self, port, stop):
        try:
            import serial
        except ImportError:
            self._say("problem", "pyserial is missing: pip install pyserial")
            return
        while not stop.is_set():
            name = _choose_port(port)
            if name is None:
                self._say("busy", "Waiting for the USB cable…")
                stop.wait(1.0)
                continue
            self._say("busy", f"Opening {name}…")
            try:
                with serial.Serial(name, 115200, timeout=0.02,
                                   write_timeout=1.0) as cable:
                    self._read(cable, stop)
            except (serial.SerialException, OSError) as exc:
                if not stop.is_set():
                    self._say("problem", _explain(name, exc))
                    stop.wait(1.0)                   # then try again

    def _read(self, cable, stop):
        parser = FrameParser()
        self.input.restart()
        said_hello, last_frame, was_held = -1e9, time.monotonic(), False
        self._say("busy", "Port open, waiting for the board…")
        while not stop.is_set():
            now = time.monotonic()
            if now - said_hello >= self.HELLO_SEC:
                cable.write(b"hello\n")
                said_hello = now
            data = cable.read(max(1, cable.in_waiting))
            frames = parser.feed(data) if data else []
            if parser.lines:
                self._read_text(parser)
            if frames:
                last_frame = now
                if frames[-1][1] != USB_SAMPLE_RATE:
                    self._say("problem", f"The board sends {frames[-1][1]} "
                              f"samples/s, config.py expects {USB_SAMPLE_RATE}")
                    continue
                new = self.input.process(frames)
                start = self._store.write(new.signal, self.name, new.raw,
                                          new.cut, new.slow)
                for offset, button in new.held:
                    if button and not was_held and start is not None:
                        self._store.add_mark(start + offset)
                    was_held = button
                self._report()
            elif now - last_frame > 2.0:
                self._say("problem", self._error or "No data from the board. Is "
                          "needle_usb_v6 on it, and no other program using it?")

    def _read_text(self, parser):
        for line in parser.lines:
            if "ADC ERROR" in line:
                self._error = line
            elif "cal=" in line:
                self._error = None
                self.input.set_calibration(line)
        parser.lines = []

    def _report(self):
        text = f"Streaming, {USB_SAMPLE_RATE / 1000:g} kHz"
        if self.input.lost:
            text += f"  ·  {self.input.lost * 5} ms lost"
        if self.input.steps_fit is False:
            text += "  ·  steps of another board (learn_steps.py)"
        if self.input.clipped > 0.001:
            self._say("problem", text + "  ·  signal too strong (clipping)")
        else:
            self._say("streaming", text)


def _explain(port, exc):
    text = str(exc)
    if any(word in text for word in ("disconnected", "not configured",
                                     "ClearCommError", "No such file",
                                     "FileNotFound")):
        return "Cable unplugged. Waiting for it to come back…"
    if "busy" in text.lower() or "denied" in text.lower():
        return (f"{port} is used by another program (close the Arduino "
                "Serial Monitor)")
    return f"USB problem, trying again… ({text[:80]})"
