"""Live sound, locked to the plots.

`AudioPlayer` does not get its own copy of the signal. It reads the shared
SignalStore by sample number, so it always knows WHICH sample is coming out of
the speaker - `audible_position()`. The plots use that number as "now", which
is why the sound, the waveform, the wavelet and the tissue colors line up.

The sensor and the sound card have separate clocks that drift apart. Instead
of dropping samples (clicks) or letting the delay grow, the playback speed is
steered a tiny bit (typically below 1 %).

The volume is set with the gain slider, or it sets itself (auto_volume.py).
"""
import numpy as np

from auto_volume import AutoVolume
from config import (AUDIO_AUTO, AUDIO_BLOCK, AUDIO_GAIN_DB, AUDIO_MAX_STEER,
                    AUDIO_RESYNC_MS, SAMPLE_RATE, VIEW_DELAY_MS)


def list_audio_devices():
    try:
        import sounddevice as sd
        print("=== Audio devices ===")
        print(sd.query_devices())
        print("=====================")
    except Exception as exc:  # noqa: BLE001
        print(f"(could not query audio devices: {exc})")


class AudioPlayer:
    def __init__(self, store, samplerate=SAMPLE_RATE, device=None,
                 delay_ms=VIEW_DELAY_MS):
        self._store = store
        self._rate = samplerate
        self._device = device
        self._delay = delay_ms / 1000.0
        self._stream = None
        self._pos = None        # next sample to hand to the sound card (float)
        self._err = 0.0         # smoothed distance from where we should be (s)
        self._mark = None       # (time it becomes audible, its sample, speed)
        self.gain_db = AUDIO_GAIN_DB    # position of the gain slider
        self.trim_db = 0.0      # a replayed recording may need less than the needle
        self._auto = AUDIO_AUTO         # does the slider move by itself?
        self._volume = AutoVolume(samplerate)
        self._gain = 0.0        # the gain at the end of the last block
        self.resyncs = 0        # how often playback had to jump (diagnostics)
        self.error = None       # why sound could not start, or None

    # --- on / off ---------------------------------------------------------
    @property
    def enabled(self):
        return self._stream is not None

    @enabled.setter
    def enabled(self, on):
        """The sound card is opened only while sound is on, so switching sound
        off and on again also picks up newly plugged-in headphones."""
        if on and self._stream is None:
            self._pos, self._mark, self._err, self.error = None, None, 0.0, None
            self._gain = 0.0
            try:
                import sounddevice as sd
                stream = sd.OutputStream(
                    samplerate=self._rate, channels=1, dtype="float32",
                    blocksize=AUDIO_BLOCK, latency="low", device=self._device,
                    callback=self._callback)
                stream.start()
                self._stream = stream
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                print(f"[audio] could not start sound: {exc}")
        elif not on and self._stream is not None:
            stream, self._stream, self._mark = self._stream, None, None
            stream.stop()
            stream.close()

    def stop(self):
        self.enabled = False

    # --- how loud? --------------------------------------------------------
    @property
    def auto(self):
        return self._auto

    @auto.setter
    def auto(self, on):
        if on:                                   # go on from where it is now
            self._volume.gain_db = self.gain_db + self.trim_db
        self._auto = on

    def another_source(self, trim_db=0.0):
        """The signal comes from somewhere else now."""
        self.trim_db = trim_db
        self._volume.forget()

    # --- the clock the plots follow ---------------------------------------
    def audible_position(self):
        """Sample number leaving the speaker right now, or None if sound is
        off / not running yet."""
        stream, mark = self._stream, self._mark
        if stream is None or mark is None:
            return None
        audible_at, sample, speed = mark
        pos = sample + (stream.time - audible_at) * self._rate * speed
        return min(pos, float(self._store.count))

    # --- sound card callback (runs on the audio thread) ---------------------
    def _callback(self, outdata, frames, time_info, status):
        now, dac = time_info.currentTime, time_info.outputBufferDacTime
        latency = dac - now
        if not 0.0 < latency < 1.0:          # some drivers do not report it
            latency = AUDIO_BLOCK / self._rate
            now = self._stream.time if self._stream is not None else now
            dac = now + latency
        self._mark = self._render(outdata[:, 0], frames, latency, dac)

    def _render(self, out, frames, latency, dac):
        """Fill `out` with the next `frames` samples. Separate from the
        callback so the tests can run it without a sound card."""
        newest = self._store.count
        # what should be HEARD when this block reaches the speaker
        target = newest + (latency - self._delay) * self._rate
        jump = self._pos is None
        if not jump:
            self._err += 0.05 * ((target - self._pos) / self._rate - self._err)
            jump = abs(self._err) * 1000.0 > AUDIO_RESYNC_MS
        if jump:
            if self._pos is not None:
                self.resyncs += 1
            self._pos, self._err = max(target, 0.0), 0.0
        speed = 1.0 + float(np.clip(self._err, -AUDIO_MAX_STEER,
                                    AUDIO_MAX_STEER))
        start = self._pos
        idx = start + speed * np.arange(frames)
        first = int(np.floor(start))
        seg = self._store.read(first, first + int(np.ceil(frames * speed)) + 3)
        sound = np.interp(idx - first, np.arange(seg.size), seg)
        wanted = self._volume.follow(self._store, frames / self._rate)
        if self._auto:               # it listens all the time, so that it knows the
            self.gain_db = wanted - self.trim_db         # background when it is needed
        gain = 10.0 ** ((self.gain_db + self.trim_db) / 20.0)
        if jump:                                 # soft start, no click
            self._gain = 0.0
        sound *= np.linspace(self._gain, gain, frames)
        self._gain = gain
        out[:] = np.tanh(sound)                  # soft limit: never harsh
        # Data ran out (cable unplugged): the rest of the block is silence;
        # wait there until new samples arrive.
        self._pos = min(start + frames * speed, float(max(newest, 0)))
        return dac, start, speed
