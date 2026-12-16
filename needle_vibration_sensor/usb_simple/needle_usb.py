#!/usr/bin/env python3
"""Needle piezo sensor over the USB cable: live puncture detection, live plot, and recording.

Install once:   pip install pyserial numpy scipy matplotlib

Run (it ALWAYS records: every run makes a new file in the "recordings" folder next to this script):
    python needle_usb.py                         # finds the SuperMini, prints punctures, records
    python needle_usb.py --plot                  # + live waveform window
    python needle_usb.py --name fat              # file name starts with "fat" (e.g. tissue type)
    python needle_usb.py --seconds 20            # stop after 20 s (otherwise Ctrl+C or the Stop button)
    python needle_usb.py --out test.wav          # choose the exact file name
    python needle_usb.py --no-save               # only watch, don't record
    python needle_usb.py --port COM5             # if it can't find the port by itself
    python needle_usb.py --ports                 # list the ports

Close the Arduino Serial Monitor first: only one program can use the port.
Each run saves:
    recordings/<name>_<date>_<time>.wav          16-bit, lossless (12-bit ADC codes x16), 80 000 samples/s
    recordings/<name>_<date>_<time>_events.csv   one line per detected puncture (time in s, strength)
The WAV is kept valid while recording, so stopping with PyCharm's Stop button does not lose it.
"""
import argparse
import os
import signal as os_signal
import collections
import struct
import sys
import threading
import time

import numpy as np
from scipy import signal

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("please run:  pip install pyserial")

HDR = struct.Struct("<4sIIBBBB")          # 'NDL1', seq, fs, fmt, nch, trig, reserved
ESPRESSIF_VID = 0x303A


# ------------------------------------------------------------------ USB link
def find_port():
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == ESPRESSIF_VID:
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    sys.exit(f"SuperMini not found (ports: {names}). Plug it in, or give --port COMx")


class Usb:
    def __init__(self, port):
        self.port = port
        self.ser = None
        self.buf = bytearray()
        self.text = bytearray()
        self.stop = threading.Event()
        self._open()
        threading.Thread(target=self._hello, daemon=True).start()

    def _open(self):
        # Open WITHOUT touching DTR/RTS: on the ESP32-S3 USB port those lines reset the chip
        # (that is how the Arduino IDE restarts it for an upload).
        while True:
            try:
                s = serial.Serial()
                s.port, s.baudrate, s.timeout = self.port, 115200, 0.02   # native USB: baud is ignored
                s.dtr, s.rts = False, False
                s.open()
                self.ser = s
                return
            except (serial.SerialException, OSError) as e:
                print(f"   can't open {self.port} ({e}) - retrying ...")
                time.sleep(1.0)

    def _reopen(self):
        print("   USB link lost (board reset or unplugged) - reconnecting ...")
        try:
            self.ser.close()
        except Exception:
            pass
        time.sleep(1.0)
        self.buf.clear()
        self._open()
        print(f"   reconnected to {self.port}")

    def _hello(self):                             # tells the ESP32 to keep streaming
        while not self.stop.is_set():
            try:
                self.ser.write(b"hello\n")
            except Exception:
                pass                              # the main loop handles reconnecting
            self.stop.wait(1.0)

    def _show_text(self, chunk):
        """Print readable text lines the ESP32 sends (boot messages, 'ready' line) - helps when debugging."""
        for b in chunk:
            if b in (10, 13):
                line = self.text.decode("ascii", "ignore").strip()
                if len(line) > 3 and "NDL1" not in line:
                    print(f"   board says: {line}")
                self.text.clear()
            elif 32 <= b < 127:
                self.text.append(b)
                if len(self.text) > 200:
                    self.text.clear()
            else:
                self.text.clear()                 # binary data, not text

    def packet(self, timeout=0.5):
        """Next packet (bytes starting with b'NDL1') or None."""
        t_end = time.time() + timeout
        while True:
            i = self.buf.find(b"NDL1")
            if i >= 2:
                n = struct.unpack_from("<H", self.buf, i - 2)[0]
                if not 16 <= n <= 1500:           # not a real frame start
                    del self.buf[:i + 1]
                    continue
                if len(self.buf) >= i + n:
                    pkt = bytes(self.buf[i:i + n])
                    del self.buf[:i + n]
                    return pkt
            elif i >= 0:
                del self.buf[:i + 1]
                continue
            elif len(self.buf) > 4096:            # text line from the ESP32: skip
                del self.buf[:-4]
            if time.time() > t_end:
                return None
            try:
                chunk = self.ser.read(max(1, self.ser.in_waiting))
            except (serial.SerialException, OSError):
                self._reopen()
                return None
            if self.buf.find(b"NDL1") < 0 and len(self.buf) < 64:
                self._show_text(chunk)            # only while not inside the binary stream
            self.buf += chunk

    def close(self):
        self.stop.set()
        self.ser.close()


# ------------------------------------------------------------------ WAV file that is always valid
class WavWriter:
    """16-bit mono WAV. The header is rewritten every second, so the file is playable even if the
    script is killed (PyCharm Stop button, closed terminal, unplugged laptop)."""

    def __init__(self, path, fs):
        self.f = open(path, "wb")
        self.fs, self.frames, self.t_patch = fs, 0, time.time()
        self._header()

    def _header(self):
        n = 2 * self.frames
        self.f.seek(0)
        self.f.write(b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " +
                     struct.pack("<IHHIIHH", 16, 1, 1, self.fs, 2 * self.fs, 2, 16) + b"data" + struct.pack("<I", n))
        self.f.seek(0, 2)

    def writeframes(self, data):
        self.f.write(data)
        self.frames += len(data) // 2
        if time.time() - self.t_patch > 1.0:
            self._header()
            self.f.flush()
            self.t_patch = time.time()

    def close(self):
        self._header()
        self.f.close()


# ------------------------------------------------------------------ puncture detector
class Detector:
    """Band-pass 50 Hz - 20 kHz, RMS of each 5 ms block vs. the median of the last ~2 s of quiet blocks."""

    def __init__(self, fs, k=5.0, min_rms=0.004, refractory_s=0.060):
        self.fs, self.k, self.min_rms = fs, k, min_rms
        self.sos = signal.butter(4, [50, min(20000, 0.45 * fs)], btype="band", fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.base = collections.deque(maxlen=400)
        self.n = 0
        self.last = -10 ** 9
        self.refr = int(refractory_s * fs)

    def push(self, x):
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        rms = float(np.sqrt(np.mean(y ** 2)))
        start, self.n = self.n, self.n + len(x)
        base = np.median(self.base) if len(self.base) > 20 else None
        if base is not None and rms > max(self.k * base, self.min_rms) and start - self.last > self.refr:
            a = np.abs(y)
            onset = start + int(np.argmax(a > 0.5 * a.max()))
            self.last = onset
            return onset / self.fs, rms / base
        self.base.append(rms)                     # baseline only from quiet blocks
        return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="e.g. COM5 or /dev/ttyACM0 (default: find the SuperMini)")
    ap.add_argument("--ports", action="store_true", help="list serial ports and exit")
    ap.add_argument("--out", help="WAV file name (default: recordings/<name>_<date>_<time>.wav)")
    ap.add_argument("--name", default="needle", help="start of the file name, e.g. fat, muscle, liver")
    ap.add_argument("--no-save", action="store_true", help="don't record, only watch")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    ap.add_argument("--plot", action="store_true", help="show a live waveform")
    ap.add_argument("--k", type=float, default=5.0, help="detection threshold = k x background")
    a = ap.parse_args()

    if a.ports:
        for p in list_ports.comports():
            print(f"{p.device:20s} {p.description}")
        return

    os_signal.signal(os_signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    port = a.port or find_port()
    usb = Usb(port)
    print(f"connected to {port}, waiting for data ...")

    wav, events, det, fs, last_seq = None, None, None, None, None
    got = lost = 0
    plot_buf = None
    t0 = t_stat = time.time()
    t_warn = 0.0
    if a.plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 4))
        line, = ax.plot([], [], lw=0.6)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("signal (full scale = 1)")
        ax.set_title("needle sensor - GPIO1")
        plt.show(block=False)
        t_draw = 0.0

    try:
        while not (a.seconds and time.time() - t0 > a.seconds):
            pkt = usb.packet()
            if pkt is None:
                if time.time() - t_warn > 3:
                    t_warn = time.time()
                    print("   no data yet - check: needle_usb.ino uploaded with 'USB CDC On Boot: Enabled', "
                          "Serial Monitor closed, press RST on the board")
                continue
            _, seq, fs_pkt, fmt, nch, trig, _ = HDR.unpack_from(pkt)
            codes = np.frombuffer(pkt[HDR.size:], "<u2")
            if fmt != 1 or nch != 1:
                continue
            if det is None:
                fs = fs_pkt
                det = Detector(fs, a.k)
                print(f"streaming {fs} samples/s")
                if not a.no_save:
                    if not a.out:
                        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
                        os.makedirs(folder, exist_ok=True)
                        a.out = os.path.join(folder, f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}.wav")
                    wav = WavWriter(a.out, fs)
                    events = open(a.out[:-4] + "_events.csv", "w")
                    events.write("time_s,strength_x_background\n"); events.flush()
                    print(f"recording to {a.out}")
                if a.plot:
                    plot_buf = np.zeros(2 * fs, np.float32)
                    line.set_xdata(np.arange(len(plot_buf)) / fs)
                    ax.set_xlim(0, 2)
            if last_seq is not None and seq > last_seq + 1:          # missed frames: keep the time axis right
                gap = seq - last_seq - 1
                lost += gap
                filler = np.full(gap * len(codes), 2048, np.uint16)
                det.push(np.zeros(len(filler)))
                if wav:
                    wav.writeframes(((filler.astype(np.int32) - 2048) * 16).astype("<i2").tobytes())
            last_seq = seq
            got += 1

            x = (codes.astype(np.float64) - 2048.0) / 2048.0       # centred, full scale = 1
            if wav:
                wav.writeframes(((codes.astype(np.int32) - 2048) * 16).astype("<i2").tobytes())
            ev = det.push(x)
            if ev:
                print(f"[{ev[0]:8.3f} s] PUNCTURE  (x{ev[1]:.1f} above background)", flush=True)
                if events:
                    events.write(f"{ev[0]:.4f},{ev[1]:.2f}\n"); events.flush()

            if a.plot:
                plot_buf = np.roll(plot_buf, -len(x)); plot_buf[-len(x):] = x
                if time.time() - t_draw > 0.05:
                    line.set_ydata(plot_buf)
                    fig.canvas.draw_idle(); fig.canvas.flush_events()
                    t_draw = time.time()
                    if not plt.fignum_exists(fig.number):
                        break

            if time.time() - t_stat > 5:
                t_stat = time.time()
                mv = np.mean(codes) / 4095 * 3100
                print(f"   ok: {got} frames, lost {lost} ({100 * lost / max(1, got + lost):.2f} %), "
                      f"GPIO1 rest level ~{mv:.0f} mV", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        usb.close()
        if wav:
            wav.close()
            events.close()
            print(f"saved {a.out}  ({wav.frames / fs:.1f} s)")
            print(f"saved {a.out[:-4]}_events.csv")


if __name__ == "__main__":
    main()
