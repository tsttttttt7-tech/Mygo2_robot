"""needle_listen.py - hear the needle live.

Streams the piezo from the ESP32-S3 SuperMini (needle_usb_v6.ino, NDL1 frames, 80 kHz) to your
speakers or headphones.  Nothing else: no classifier, no window.

    pip install pyserial numpy scipy sounddevice
    python needle_listen.py                    # find the board, play it (settings at the top of this file)
    python needle_listen.py --gain 30          # louder (+30 dB)
    python needle_listen.py --save             # also record to recordings/listen_*.wav
    python needle_listen.py --hum 50           # remove 50 Hz mains hum (use 60 in the Americas)
    python needle_listen.py --port COM5        # choose the port
    python needle_listen.py --devices          # list the sound outputs, then use --out N

Use headphones: with speakers the sound can feed back into the needle.
Ctrl+C stops.
"""
import argparse, queue, struct, sys, threading, time, wave
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, firwin, iirnotch, lfilter, sosfilt, sosfilt_zi, tf2sos

# ===================== SETTINGS (edit here, then just press Run) =====================
GAIN_DB   = 20.0      # volume in dB, 0 ... 60
HUM_HZ    = 50        # mains hum to remove: 50, 60, or None
RATE      = 40000     # output rate: 16000 / 20000 / 40000
SAVE_WAV  = False     # True = also save recordings/listen_<time>.wav
LATENCY_S = 0.15      # audio buffer; raise to 0.3 if it crackles
PORT      = None      # None = find the SuperMini automatically, or e.g. "COM5"
# =====================================================================================

USB_VID = 0x303A                                   # Espressif native USB
HDR = struct.Struct("<4sIIBBBB")                   # 'NDL1', seq, fs, fmt, nch, trig, adc-overflow


class Board:
    """Reads NDL1 frames and returns float audio at the board's own rate (codes -> -1..1, DC removed)."""

    def __init__(self, port):
        import serial
        self.serial = serial
        self.port, self.s = port, None
        self.buf = bytearray()
        self.fs = None
        self.last_seq, self.lost, self.rest = None, 0, None
        self.marks = 0
        self._mark_prev = False
        self.stop_flag = False
        self.q = queue.Queue(maxsize=400)          # 2 s of frames
        self._open()

    def _open(self):
        while not self.stop_flag:
            try:
                s = self.serial.Serial()
                s.port, s.baudrate, s.timeout = self.port, 115200, 0.05
                s.dtr = s.rts = False              # opening with DTR/RTS would reset the S3
                s.open()
                self.s = s
                return
            except (self.serial.SerialException, OSError) as e:
                print(f"\n   can't open {self.port} ({e}) - retrying ...", flush=True)
                time.sleep(1.0)

    def start(self):
        threading.Thread(target=self._hello, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()

    def close(self):
        self.stop_flag = True
        try: self.s.close()
        except Exception: pass

    def _hello(self):                               # the board streams only while it hears "hello"
        while not self.stop_flag:
            try: self.s.write(b"hello\n")
            except Exception: pass
            time.sleep(1.0)

    def _read(self):
        while not self.stop_flag:
            try:
                data = self.s.read(max(1, self.s.in_waiting))
            except Exception:
                if self.stop_flag: return
                print("\n   USB link lost - reconnecting ...", flush=True)
                try: self.s.close()
                except Exception: pass
                time.sleep(1.0); self.buf.clear(); self._open(); continue
            self.buf += data
            while True:
                i = self.buf.find(b"NDL1")
                if i < 0:
                    del self.buf[:-5]; break
                if i < 2:
                    del self.buf[:i + 1]; continue
                n = struct.unpack_from("<H", self.buf, i - 2)[0]
                if not HDR.size <= n <= 8192:
                    del self.buf[:i + 1]; continue
                del self.buf[:i - 2]
                if len(self.buf) < 2 + n:
                    break
                pkt = bytes(self.buf[2:2 + n]); del self.buf[:2 + n]
                self._frame(pkt)

    def _frame(self, pkt):
        _, seq, fs, fmt, nch, trig, _ = HDR.unpack_from(pkt)
        if fmt != 1 or nch != 1:
            return
        codes = np.frombuffer(pkt[HDR.size:], "<u2").astype(np.float64)
        if not len(codes):
            return
        self.fs = self.fs or fs
        if self.last_seq is not None:
            gap = (seq - self.last_seq - 1) & 0xFFFFFFFF
            if 0 < gap < 2000:                      # lost frames -> silence, keeps the timing
                self.lost += gap
                self._put(np.zeros(gap * len(codes)))
        self.last_seq = seq
        m = bool(trig & 1)
        if m and not self._mark_prev:
            self.marks += 1
            print(f"\n   MARK {self.marks} (BOOT pressed)", flush=True)
        self._mark_prev = m
        if self.rest is None:
            self.rest = float(np.median(codes))
        self.rest += (codes.mean() - self.rest) * min(1.0, len(codes) / (2.0 * fs))   # slow DC follower
        self._put((codes - self.rest) / 2048.0)

    def _put(self, x):
        try: self.q.put_nowait(x)
        except queue.Full: pass


def find_port(port):
    from serial.tools import list_ports
    if port:
        return port
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == USB_VID:
            return p.device
    sys.exit("SuperMini not found (ports: " + (", ".join(p.device for p in ports) or "none") +
             "). Plug it in, or use --port COM5 / --port /dev/ttyACM0")


class Chain:
    """board rate -> output rate: anti-alias low-pass + decimate, 40 Hz high-pass, optional hum notch, gain, limiter."""

    def __init__(self, fs_in, fs_out, gain_db, hum):
        if fs_in % fs_out:
            sys.exit(f"--rate must divide the board rate {fs_in} (e.g. 16000, 20000, 40000)")
        self.d = fs_in // fs_out
        self.h = firwin(20 * self.d + 1, 0.45 * fs_out, fs=fs_in) if self.d > 1 else np.array([1.0])
        self.zi_h = np.zeros(len(self.h) - 1)
        self.ph = 0
        sos = [butter(2, 40, "hp", fs=fs_out, output="sos")]
        if hum:
            for k in (1, 2, 3):
                if k * hum < fs_out / 2:
                    sos.append(tf2sos(*iirnotch(k * hum, 30, fs=fs_out)))
        self.sos = np.vstack(sos)
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.g = 10 ** (gain_db / 20)

    def __call__(self, x):
        y, self.zi_h = lfilter(self.h, 1.0, x, zi=self.zi_h)
        y = y[self.ph::self.d]
        self.ph = (self.ph - len(x)) % self.d
        y, self.zi = sosfilt(self.sos, y, zi=self.zi)
        return y


def number(name, text, default, lo, hi, cast=float):
    """forgiving number: '20', '20dB', ' 20 ' -> 20.  Anything else or out of range -> default + a warning."""
    if text is None:
        return default
    t = str(text).strip().lower().replace("db", "").replace("hz", "").strip()
    try:
        v = cast(float(t))
        if lo <= v <= hi:
            return v
    except ValueError:
        pass
    print(f"   ! {name} = {text!r} is not valid (use a number from {lo} to {hi}) -> using {default}")
    return default


def main():
    ap = argparse.ArgumentParser(description="Hear the needle piezo live.")
    ap.add_argument("--port")
    ap.add_argument("--gain", help="volume in dB, 0..60 (default from SETTINGS)")
    ap.add_argument("--rate", help="output rate: 16000 / 20000 / 40000")
    ap.add_argument("--hum", help="notch mains hum: 50 or 60 (0 = off)")
    ap.add_argument("--save", action="store_true", help="also save recordings/listen_<time>.wav (no gain)")
    ap.add_argument("--latency", help="audio buffer in s (more = fewer drop-outs)")
    ap.add_argument("--out", type=int, default=None, help="sound output device number (see --devices)")
    ap.add_argument("--devices", action="store_true", help="list sound devices and exit")
    a, extra = ap.parse_known_args()
    if extra:
        print(f"   ! ignoring unknown extra words: {' '.join(extra)}")
    a.gain = number("--gain", a.gain, GAIN_DB, -20, 60)
    a.rate = number("--rate", a.rate, RATE, 8000, 80000, int)
    a.hum = number("--hum", a.hum, HUM_HZ or 0, 0, 70) or None
    a.latency = number("--latency", a.latency, LATENCY_S, 0.02, 2.0)
    a.save = a.save or SAVE_WAV
    a.port = a.port or PORT

    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("pip install sounddevice")
    try:
        import serial  # noqa: F401
    except ImportError:
        sys.exit("pip install pyserial")
    if a.devices:
        print(sd.query_devices()); return

    port = find_port(a.port)
    b = Board(port)
    b.start()
    print(f"board on {port}, waiting for audio ...", flush=True)
    t0 = time.time()
    while b.fs is None:
        if time.time() - t0 > 5:
            b.close()
            sys.exit("no NDL1 frames in 5 s - is needle_usb_v6.ino uploaded? Close the Arduino Serial Monitor.")
        time.sleep(0.05)
    fs = a.rate
    chain = Chain(b.fs, fs, a.gain, a.hum)

    # ring buffer between the USB thread (board clock) and the sound card (its own clock)
    ring = np.zeros(fs * 4, np.float32)
    st = dict(w=0, r=0, under=0)
    lock = threading.Lock()
    target = int(a.latency * fs)

    def callback(out, frames, _time, _status):
        with lock:
            have = st["w"] - st["r"]
            if have > 3 * target:                   # board clock faster -> skip ahead
                st["r"] = st["w"] - target; have = target
            if have < frames:                       # not enough yet -> silence (re-buffer)
                out[:, 0] = 0; st["under"] += 1; return
            idx = (st["r"] + np.arange(frames)) % len(ring)
            out[:, 0] = ring[idx]
            st["r"] += frames

    wav = None
    if a.save:
        Path("recordings").mkdir(exist_ok=True)
        name = Path("recordings") / f"listen_{datetime.now():%Y%m%d_%H%M%S}.wav"
        wav = wave.open(str(name), "wb")
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(fs)
        print(f"saving {name}  ({fs} Hz, without the --gain)")

    stream = sd.OutputStream(samplerate=fs, channels=1, dtype="float32", device=a.out,
                             latency=a.latency, callback=callback)
    stream.start()
    print(f"playing at {fs} Hz, gain {a.gain:+.0f} dB" + (f", hum notch {a.hum:g} Hz" if a.hum else "") +
          "  -  Ctrl+C to stop\n")

    peak, last = 0.0, time.time()
    try:
        while True:
            x = b.q.get(timeout=3.0)
            y = chain(x)
            if wav:
                wav.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
            z = y * chain.g
            z = np.tanh(z)                          # soft limiter: no harsh clipping, protects ears
            peak = max(peak, float(np.abs(y).max()) if len(y) else 0.0)
            with lock:
                idx = (st["w"] + np.arange(len(z))) % len(ring)
                ring[idx] = z
                st["w"] += len(z)
            if time.time() - last > 0.25:
                db = 20 * np.log10(peak + 1e-9)
                bar = "#" * int(np.clip((db + 70) / 2, 0, 35))
                print(f"\r   level {db:6.1f} dBFS |{bar:<35}| lost frames {b.lost}  gaps {st['under']}   ",
                      end="", flush=True)
                peak, last = 0.0, time.time()
    except queue.Empty:
        print("\n   no data for 3 s - board stopped streaming")
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop(); stream.close()
        b.close()
        if wav:
            wav.close()
        print("\nstopped.")


if __name__ == "__main__":
    main()
