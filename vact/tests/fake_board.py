"""A pretend needle board for testing without hardware: it speaks exactly the
protocol of needle_usb_v6.ino.

    frames(...)      builds the bytes the board would send
    FakeBoard(...)   sends them in real time through a virtual serial port
                     (Mac and Linux only)

Run it directly to try the whole app without the needle:

    python tests/fake_board.py recording.wav
    -> prints a port name; put it in USB_PORT in config.py, start main.py
"""
import os
import struct
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import STATIC_STEPS  # noqa: E402

FS = 80000
N = 400
CAL = [int(i * 256 / 4095 * 3105) for i in range(16)] + [3105]
READY = ("\r\nneedle_usb v6 ready: GPIO1, %d samples/s, cal=%s\r\n"
         % (FS, ",".join(map(str, CAL)))).encode()


def frame(seq, codes, button=False, overflows=0, fs=FS):
    body = b"NDL1" + struct.pack("<IIBBBB", seq, fs, 1, 1, int(button),
                                 overflows) + np.asarray(codes, "<u2").tobytes()
    return struct.pack("<H", len(body)) + body


def to_codes(volts_ac, bias_mv=1650.0, noise=1.1, seed=0, jumps=2800.0,
             steps=STATIC_STEPS):
    """Signal in millivolts -> 12-bit ADC codes, with the static of the real
    converter: a little noise, single samples that jump (so many per second),
    and uneven steps."""
    x = (np.asarray(volts_ac, float) + bias_mv) / 3105.0 * 4095.0
    rng = np.random.RandomState(seed)
    x = x + noise * rng.randn(x.size)
    at = np.flatnonzero(rng.rand(x.size) < jumps / FS)
    x[at] += rng.choice((-1.0, 1.0), at.size) * (6.0 + rng.exponential(6.0, at.size))
    if steps is None:
        return np.clip(np.round(x), 0, 4095).astype(np.uint16)
    code = np.arange(4096)
    voltage = code + np.asarray(steps)[code % len(steps)]
    code = np.argsort(voltage)                    # the code with the nearest voltage
    edges = (voltage[code][1:] + voltage[code][:-1]) / 2.0
    return code[np.searchsorted(edges, x)].astype(np.uint16)


class FakeBoard:
    def __init__(self, codes, clock=1.0, buttons=(), loop=False):
        """clock: 1.008 = this board samples 0.8 % too fast.
        buttons: times (s) at which BOOT is pressed for 0.2 s."""
        import pty
        import tty
        self._master, slave = pty.openpty()
        tty.setraw(slave)
        self._slave = slave                       # keep it open
        self.port = os.ttyname(slave)
        os.set_blocking(self._master, False)
        self._codes, self._clock, self._loop = np.asarray(codes), clock, loop
        self._buttons = buttons
        self.sent = 0                             # frames written to the cable
        self.dropped = 0                          # frames the cable had no room for
        self.done = threading.Event()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._quit.set()
        self._thread.join(2.0)
        os.close(self._master)
        os.close(self._slave)

    def _write(self, data):
        while data and not self._quit.is_set():
            try:
                data = data[os.write(self._master, data):]
            except BlockingIOError:
                time.sleep(0.0005)

    def _run(self):
        seq, hello, ready, t0, i = 0, -1e9, 0.0, None, 0
        while not self._quit.is_set():
            now = time.monotonic()
            try:
                if os.read(self._master, 1000):
                    hello = now
            except (BlockingIOError, OSError):
                pass
            if now - ready > 2.0:
                self._write(READY)
                ready = now
            if now - hello > 5.0:                 # nobody listens
                t0 = None
                time.sleep(0.01)
                continue
            if t0 is None:
                t0, i0 = now, i
            due = i0 + int((now - t0) * FS * self._clock) // N
            while i < due and not self._quit.is_set():
                a = i * N
                if self._loop:
                    a %= max(1, self._codes.size // N * N)
                if a + N > self._codes.size:
                    self.done.set()
                    return
                t = i * N / FS
                button = any(b <= t < b + 0.2 for b in self._buttons)
                self._write(frame(seq, self._codes[a:a + N], button))
                self.sent += 1
                seq, i = seq + 1, i + 1
            time.sleep(0.002)


if __name__ == "__main__":
    from replay import load_for_platform
    x = load_for_platform(sys.argv[1], FS)
    board = FakeBoard(to_codes(x / np.abs(x).max() * 800.0), loop=True).start()
    print("Pretend needle board on", board.port, " (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        board.stop()
