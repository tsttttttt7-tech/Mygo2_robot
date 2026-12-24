"""The main window: puts the controls, the live timeline and the tissue panel
together.

This file only assembles widgets and passes button clicks on to the objects
that do the work (created in main.py). It does not talk to hardware and does
not compute anything.
"""
import os
import threading
import time

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QFileDialog, QFrame, QGroupBox, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QPushButton,
                             QSlider, QVBoxLayout, QWidget)

from config import SCREEN_HZ, USB_AUTOCONNECT, WAVELET_ON
from replay import load_for_platform
from save_system import SavePanel
from sensor_panel import SensorPanel
from timeline_view import TimelineView
from tissue_panel import TissuePanel


class VaWindow(QMainWindow):
    _replay_ready = pyqtSignal(object, str)        # signal, file name
    _replay_failed = pyqtSignal(str)
    _replay_ended = pyqtSignal()

    def __init__(self, needle, replay, store, playhead, player, tissue, wavelet):
        super().__init__()
        self._needle, self._replay = needle, replay
        self._store, self._playhead, self._player = store, playhead, player
        self._tissue, self._wavelet = tissue, wavelet
        self._frozen = False
        self._origin = None                 # who wrote the signal last
        self._last_count, self._last_change = store.count, 0.0
        self.setWindowTitle("8hours VA – live tissue clustering")
        self.resize(1280, 860)

        self._sensor = SensorPanel(needle)

        # --- playback & analysis ------------------------------------------------
        self._audio = QPushButton("Audio: OFF")
        self._audio.setCheckable(True)
        self._audio.toggled.connect(self._on_audio)
        self._volume = QSlider(Qt.Orientation.Horizontal)
        self._volume.setRange(-20, 50)
        self._volume.setFixedWidth(120)
        self._volume.setToolTip("Volume of the live sound. It does not change "
                                "the analysis or the saved signal.")
        self._volume_text = QLabel()
        self._volume_text.setFixedWidth(52)
        self._volume.valueChanged.connect(self._on_volume)
        self._volume.setValue(int(round(player.gain_db)))
        self._on_volume(self._volume.value())
        self._wav = QPushButton("Wavelet: OFF")
        self._wav.setCheckable(True)
        self._wav.toggled.connect(self._on_wavelet)
        self._freeze = QPushButton("❚❚ Freeze")
        self._freeze.setCheckable(True)
        self._freeze.toggled.connect(self._on_freeze)
        self._replay_btn = QPushButton("Replay a WAV…")
        self._replay_btn.setToolTip("Play a recording through the platform as "
                                    "if the needle were sending it now")
        self._replay_btn.clicked.connect(self._on_replay)
        tools = QGroupBox("Playback && analysis")
        row = QHBoxLayout(tools)
        row.setSpacing(8)
        for w in (self._audio, self._volume, self._volume_text, self._wav,
                  self._freeze, self._replay_btn):
            row.addWidget(w)
        row.addStretch()
        self._save = SavePanel(store, tissue)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(tools)
        right.addWidget(self._save)
        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(self._sensor)
        controls.addLayout(right, stretch=1)

        # --- timeline (left) and tissues (right) ----------------------------------
        self._timeline = TimelineView(store, tissue, wavelet)
        card = QFrame()
        card.setObjectName("panelCard")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(10, 8, 10, 10)
        inner.setSpacing(6)
        title = QLabel("Live signal, colored by tissue – and its Morse wavelet")
        title.setObjectName("sectionTitle")
        inner.addWidget(title)
        inner.addWidget(self._timeline, stretch=1)
        self._panel = TissuePanel(tissue, tissue.new_session)
        self._save.recording_changed.connect(self._panel.lock_session)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(card, stretch=1)
        body.addWidget(self._panel)

        root = QVBoxLayout()
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)
        root.addLayout(controls)
        root.addLayout(body, stretch=1)
        holder = QWidget()
        holder.setLayout(root)
        self.setCentralWidget(holder)     # no QScrollArea: the plots must
        #                                   always fill exactly the free space

        self._replay_ready.connect(self._start_replay)
        self._replay_failed.connect(self._show_replay_error)
        self._replay_ended.connect(self._end_replay)
        replay.on_finished = self._replay_ended.emit

        self._wav.setChecked(WAVELET_ON)
        self._timeline.show_wavelet(WAVELET_ON)

        self._screen = QTimer(self)
        self._screen.setInterval(int(1000 / SCREEN_HZ))
        self._screen.timeout.connect(self._draw)
        self._screen.start()

    def begin(self, wav=None):
        """Called once at the start: replay a file, or look for the needle."""
        if wav:
            self.replay_file(wav)
        elif USB_AUTOCONNECT:
            self._sensor.connect_now()

    # ------------------------------------------------------------------
    #  One tick moves everything
    # ------------------------------------------------------------------
    def _draw(self):
        if self._store.writer != self._origin:   # another source: its tissues
            self._origin = self._store.writer    # have nothing to do with the
            self._tissue.new_session()           # ones found before
        t = time.monotonic()
        if self._store.count != self._last_count:
            self._last_count, self._last_change = self._store.count, t
        if self._frozen:
            return
        now = self._playhead.now()        # the sample being heard right now
        self._timeline.refresh(now)
        self._panel.refresh(now, self._streaming())

    def _streaming(self):
        return self._store.count > 0 \
            and time.monotonic() - self._last_change < 0.5

    # ------------------------------------------------------------------
    #  Buttons
    # ------------------------------------------------------------------
    def _on_audio(self, on):
        self._player.enabled = on
        if on and self._player.error:
            self._audio.setChecked(False)
            QMessageBox.warning(self, "No sound", "Could not open the speaker:\n"
                                + self._player.error)
            return
        self._audio.setText("Audio: ON" if on else "Audio: OFF")
        self._playhead.reset()

    def _on_volume(self, db):
        self._player.gain_db = db
        self._volume_text.setText(f"{db:+d} dB")

    def _on_wavelet(self, on):
        self._wavelet.enabled = on
        self._timeline.show_wavelet(on)
        self._wav.setText("Wavelet: ON" if on else "Wavelet: OFF")

    def _on_freeze(self, on):
        self._frozen = on
        self._freeze.setText("▶ Live" if on else "❚❚ Freeze")

    # --- replay -------------------------------------------------------------------
    def _on_replay(self):
        if self._replay.running:                          # button says "Stop"
            self._replay.stop()
            self._end_replay()
            return
        path, _ = QFileDialog.getOpenFileName(self, "Choose a recording", "",
                                              "WAV files (*.wav *.WAV)")
        if path:
            self.replay_file(path)

    def replay_file(self, path):
        self._replay_btn.setEnabled(False)

        def load():                    # reading and resampling can take a while
            try:
                signal = load_for_platform(path, self._store.rate)
            except Exception as exc:  # noqa: BLE001
                self._replay_failed.emit(f"{os.path.basename(path)}: {exc}")
                return
            self._replay_ready.emit(signal, os.path.basename(path))

        threading.Thread(target=load, daemon=True).start()

    def _start_replay(self, signal, name):
        self._replay_btn.setEnabled(True)
        self._replay_btn.setText("■ Stop replay")
        self._freeze.setChecked(False)
        if self._store.recorded_samples:           # never mix two sources in
            self._save.stop()                      # one recording
        self._store.source = self._replay.name     # the needle waits meanwhile
        self._tissue.new_session()
        self._origin = self._store.writer = self._replay.name
        self._replay.start(signal)
        self.statusBar().showMessage(f"Replaying {name}")

    def _end_replay(self):
        # if the needle is connected, its live signal would now push the replay
        # off the screen: hold the picture until the user presses "Live"
        self._draw()
        self._save.stop()                  # a recording ends with its source
        if self._needle.running:
            self._freeze.setChecked(True)
        self._store.source = None
        self._replay_btn.setText("Replay a WAV…")
        self.statusBar().showMessage("Replay finished", 4000)

    def _show_replay_error(self, text):
        self._replay_btn.setEnabled(True)
        QMessageBox.warning(self, "Cannot replay this file", text)

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        self._screen.stop()
        self._player.stop()
        self._replay.stop()
        self._needle.stop()
        self._wavelet.stop()
        self._tissue.stop()
        super().closeEvent(event)
