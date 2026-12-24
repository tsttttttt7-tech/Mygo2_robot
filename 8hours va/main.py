"""8hours VA - live tissue clustering for needle insertion.

This file only WIRES the pieces together and starts the app. See README.md for
how everything works, and config.py for every setting.

    needle (USB) ───┐
                    ├──> SignalStore ──┬──> AudioPlayer    (what you hear)
    WAV replay ─────┘   (one shared    ├──> TissueWorker   (which tissue)
                         signal,       ├──> WaveletWorker  (wavelet picture)
                         numbered      └──> TimelineView   (what you see)
                         samples)

    python main.py                   live, with the needle on the USB cable
    python main.py recording.wav     replay a recording as if it were live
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
from main_window import VaWindow
from replay import WavReplay
from signal_store import Playhead, SignalStore
from style import apply_theme
from tissue_worker import TissueWorker
from usb_needle import NeedleUsb
from wavelet_worker import WaveletWorker


def build():
    """Create all parts and the window (without showing it)."""
    store = SignalStore()

    # where the signal comes from
    needle = NeedleUsb(store)
    replay = WavReplay(store)

    # what happens with it
    player = AudioPlayer(store, device=OUTPUT_DEVICE)
    playhead = Playhead(store, player)
    tissue = TissueWorker(store)
    wavelet = WaveletWorker(store)
    tissue.start()
    wavelet.start()

    return VaWindow(needle, replay, store, playhead, player, tissue, wavelet)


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
