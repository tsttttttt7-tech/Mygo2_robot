"""VA - live tissue clustering for needle insertion.

This file only WIRES the pieces together and starts the app. See README.md for
how everything works, and config.py for every setting.

    needle (USB) ─┐
                  ├─> SignalStore ─┬─> TissueWorker           (which tissue)
    replay ───────┘   (one shared  │
                       signal,     └─> DenoiseWorker ─> SignalStore ─┬─> AudioPlayer
                       numbered        (wavelet, gate   (the same    ├─> WaveletWorker
                       samples)         or Wiener)       samples,    └─> TimelineView
                                                         denoised)

    python main.py                   live, with the needle on the USB cable
    python main.py raw_adc.npy       replay a recording as if it were live
    python main.py recording.wav     (WAV files work, too)
"""
import os
import sys

# All matrices here are small. Without this, the math library uses several
# threads for each of them, which doubles the processor load for no gain. It
# has to be set before numpy is loaded for the first time.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

from PyQt6.QtWidgets import QApplication

from audio_io import AudioPlayer, list_audio_devices
from config import OUTPUT_DEVICE
from denoise_worker import DenoiseWorker
from known_tissues import Known
from main_window import VaWindow
from replay import Replay
from signal_store import Playhead, SignalStore
from style import apply_theme
from tissue_worker import TissueWorker
from usb_needle import NeedleUsb
from wavelet_worker import WaveletWorker


def build():
    """Create all parts and the window (without showing it)."""
    store = SignalStore()          # the signal
    clean = SignalStore()          # the same samples, denoised: to see and hear

    # where the signal comes from
    needle = NeedleUsb(store)
    replay = Replay(store)

    # what happens with it
    tissue = TissueWorker(store, Known.load())       # tissues it was taught, if any
    denoiser = DenoiseWorker(store, clean, tissue)
    player = AudioPlayer(clean, device=OUTPUT_DEVICE)
    playhead = Playhead(clean, player)
    wavelet = WaveletWorker(clean)
    for worker in (tissue, denoiser, wavelet):
        worker.start()

    return VaWindow(needle, replay, store, clean, playhead, player, tissue,
                    denoiser, wavelet)


def main():
    list_audio_devices()
    app = QApplication(sys.argv)
    apply_theme(app)               # before any widget is built
    window = build()
    window.show()
    window.begin(sys.argv[1] if len(sys.argv) > 1 else None)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
