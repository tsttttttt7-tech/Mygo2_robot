"""The main window: puts the controls, the live timeline and the tissue panel
together.

This file only assembles widgets and passes button clicks on to the objects
that do the work (created in main.py). It does not talk to hardware and does
not compute anything.
"""
import os
import threading
import time

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QGroupBox, QHBoxLayout,
                             QLabel, QMainWindow, QMessageBox, QPushButton,
                             QSizePolicy, QSlider, QVBoxLayout, QWidget)

import style
from config import (AUDIO_GAIN_RANGE_DB, LABEL_LATE_MS, SCREEN_HZ, TISSUE_MAX,
                    USB_AUTOCONNECT, WAVELET_ON)
from denoise import METHODS
from label_keys import LabelKeys
from label_score import compare
from labels import LiveLabels, labels_file, labels_of, write_labels
from replay import load_recording, volume_trim
from save_system import SavePanel
from sensor_panel import SensorPanel
from timeline_view import TimelineView
from tissue_methods import METHODS as TISSUE_METHODS
from tissue_panel import TissuePanel


REPLAY_TEXT = "Replay a recording…"
DENOISE_TEXT = {"wavelet": "Denoise: wavelet", "gate": "Denoise: gate",
                "wiener": "Denoise: Wiener", "off": "Denoise: OFF"}
LABEL_TIP = ("Tell which tissue the needle is really in. Hold a number key as long as the\n"
             "needle is in that tissue: press 1 = T1 begins, release it = T1 ends.\n"
             "Backspace deletes the last label. A red line = the method is wrong there.\n"
             "Your labels are saved with the recording, for later improvements. The methods\n"
             "never see them. While this is on, the keys 1 to 3 do not switch the method.")
HOLD_TEXT = f"Hold 1–{TISSUE_MAX} while the needle is in that tissue"
KEEP_TEXT = "Press ● Record, or your labels are not kept"


class VaWindow(QMainWindow):
    LOOK_BACK_SEC = 300.0       # labels older than this do not count for "Agrees with you"

    _replay_ready = pyqtSignal(object, str, list, str)     # recording, path, its labels,
    #                                                why they could not be read
    _replay_failed = pyqtSignal(str)
    _replay_ended = pyqtSignal()

    def __init__(self, needle, replay, store, clean, playhead, player, tissue,
                 denoiser, wavelet):
        """store: the signal; clean: the same samples after the denoiser."""
        super().__init__()
        self._needle, self._replay = needle, replay
        self._store, self._playhead, self._player = store, playhead, player
        self._tissue, self._denoiser, self._wavelet = tissue, denoiser, wavelet
        self._labels = LiveLabels(store.rate)       # what a person says
        self._replayed = None               # (path, first sample) of a replayed file
        self._came_with_labels = False      # is this a replay of a labeled recording?
        self._lost = False                  # labels were given, but nothing is recorded
        self._scores = {}                   # how well the methods agree with the labels
        self._next_look = 0.0               # when that is computed again
        self._frozen = False
        self._origin = None                 # who wrote the signal last
        self._last_count, self._last_change = store.count, 0.0
        self.setWindowTitle("VACT – live tissue clustering")
        self.resize(1280, 860)

        self._sensor = SensorPanel(needle)

        # --- playback & analysis ------------------------------------------------
        self._audio = QPushButton("Audio: OFF")
        self._audio.setCheckable(True)
        self._audio.toggled.connect(self._on_audio)
        self._gain = QSlider(Qt.Orientation.Horizontal)
        self._gain.setRange(*AUDIO_GAIN_RANGE_DB)
        self._gain.setFixedWidth(120)
        self._gain.setToolTip("Gain: how loud the live sound is. It does not change the "
                              "analysis\nor the saved signal.")
        self._gain_text = QLabel()
        self._gain_text.setFixedWidth(86)
        self._auto = QCheckBox("Auto")
        self._auto.setToolTip("On: the gain sets itself, so that faint and loud tissue "
                              "are about\nequally loud. Move the slider, and it is yours "
                              "again.")
        self._auto.setChecked(player.auto)
        self._auto.toggled.connect(self._on_auto)
        self._show_gain()
        self._gain.valueChanged.connect(self._on_gain)
        self._wav = QPushButton("Wavelet: OFF")
        self._wav.setCheckable(True)
        self._wav.toggled.connect(self._on_wavelet)
        self._denoise = style.DropDown()
        for method in METHODS:
            self._denoise.addItem(DENOISE_TEXT[method], method)
        self._denoise.setToolTip(
            "How static is turned down in the picture and in the sound.\nThe "
            "tissue colors do not depend on this choice.")
        self._denoise.setCurrentIndex(METHODS.index(denoiser.method))
        self._denoise.currentIndexChanged.connect(self._on_denoise)
        self._freeze = QPushButton("❚❚ Freeze")
        self._freeze.setCheckable(True)
        self._freeze.toggled.connect(self._on_freeze)
        self._replay_btn = QPushButton(REPLAY_TEXT)
        self._replay_btn.setToolTip("Play a recording through the platform as "
                                    "if the needle were sending it now")
        self._replay_btn.clicked.connect(self._on_replay)
        tools = QGroupBox("Playback && analysis")
        row = QHBoxLayout(tools)
        row.setSpacing(8)
        for w in (self._audio, self._gain_text, self._gain, self._auto,
                  self._denoise, self._wav, self._freeze):
            row.addWidget(w)
        row.addStretch()
        self._save = SavePanel(store, tissue, denoiser, self._labels)
        self._label = QPushButton("Label: OFF")
        self._label.setCheckable(True)
        self._label.setToolTip(LABEL_TIP)
        self._label.toggled.connect(self._on_label)
        self._hint = QLabel()
        self._hint.setStyleSheet(f"color: {style.FG_DIM};")
        self._hint.setWordWrap(True)
        self._hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._keys = LabelKeys(self, self._labels, self._moment)
        self._keys.changed.connect(self._on_labels_changed)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(tools)
        files = QHBoxLayout()
        files.addWidget(self._save)
        files.addWidget(self._label)
        files.addWidget(self._hint, stretch=1)
        files.addWidget(self._replay_btn)
        right.addLayout(files)
        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(self._sensor)
        controls.addLayout(right, stretch=1)

        # --- timeline (left) and tissues (right) ----------------------------------
        self._timeline = TimelineView(clean, tissue, wavelet, store.marks,
                                      self._labels.parts)
        card = QFrame()
        card.setObjectName("panelCard")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(10, 8, 10, 10)
        inner.setSpacing(6)
        title = QLabel("Live signal, colored by tissue – and its Morse wavelet")
        title.setObjectName("sectionTitle")
        inner.addWidget(title)
        inner.addWidget(self._timeline, stretch=1)
        self._panel = TissuePanel(tissue, tissue.new_session, self._relearn)
        self._panel.method_changed.connect(self._on_method)
        self._save.recording_changed.connect(self._panel.lock_session)
        self._save.recording_changed.connect(self._on_recording)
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
            self._origin = self._store.writer    # and its background noise have
            self._tissue.new_session()           # nothing to do with the ones
            self._denoiser.forget()              # before
            self._player.another_source()
            self._labels.clear()
            self._scores, self._came_with_labels = {}, False
            self._show_labels()
        if self._player.auto:
            self._show_gain()
        t = time.monotonic()
        if self._store.count != self._last_count:
            self._last_count, self._last_change = self._store.count, t
        if self._frozen:
            return
        now = self._playhead.now()        # the sample being heard right now
        self._timeline.refresh(now)
        self._panel.refresh(now, self._streaming())
        if t > self._next_look and self._labels_shown():
            self._next_look = t + 0.7
            self._compare(now)

    def _streaming(self):
        return self._store.count > 0 \
            and time.monotonic() - self._last_change < 0.5

    # ------------------------------------------------------------------
    #  Labels: what a person says
    # ------------------------------------------------------------------
    def _moment(self):
        """The sample a key that moves now stands for. With the needle in the hand it is the
        newest one: the hand feels it. In a replay it is the one that is heard and seen."""
        now = self._playhead.now() if self._replayed else self._store.count
        return now - LABEL_LATE_MS / 1000.0 * self._store.rate

    def _labels_shown(self):
        """Also without labeling, if this is a replay of a recording with labels."""
        return self._keys.on or self._came_with_labels

    def _show_labels(self):
        shown = self._labels_shown()
        self._timeline.show_labels(shown)
        self._panel.labeling(self._keys.on, shown)
        self._next_look = 0.0
        self._show_agreement()
        self._show_hint()

    def _show_hint(self):
        self._hint.setText("" if not self._keys.on else KEEP_TEXT if self._lost
                           else HOLD_TEXT)

    def _show_agreement(self):
        """Numbers on the right, and the red line for the method that is chosen."""
        score, rate = self._scores.get(self._tissue.method), self._store.rate
        self._timeline.wrong = [(a * rate, b * rate) for a, b in score.wrong] \
            if score else []
        self._panel.show_person(self._labels.now, self._scores)

    def _on_recording(self):
        self._lost = False
        self._show_hint()

    def _on_label(self, on):
        self._lost = False
        self._keys.on = on
        self._label.setText("Label: ON" if on else "Label: OFF")
        self._show_labels()

    def _on_labels_changed(self):
        self._lost = not self._replayed and not self._store.recording
        self._next_look = 0.0
        self._show_agreement()
        self._show_hint()
        if self._frozen:
            self._timeline.relabel()

    def _compare(self, now):
        """How well do the methods agree with the labels of this session (of the last
        minutes, if it is a long one)?"""
        rate = self._store.rate
        first = max(self._tissue.session_start, int(now - self.LOOK_BACK_SEC * rate))
        parts = [(k, a / rate, b / rate) for k, a, b in self._labels.parts(first, int(now))]
        samples = np.arange(first, int(now), self._tissue.hop) if parts else ()
        self._scores = {m: compare(parts, self._tissue.labels_at(samples, m),
                                   np.asarray(samples) / rate) if parts else None
                        for m in TISSUE_METHODS}
        self._show_agreement()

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

    def _show_gain(self):
        """The slider and its number follow the player."""
        db = int(round(self._player.gain_db))
        self._gain.blockSignals(True)            # this is not the user's hand
        self._gain.setValue(db)
        self._gain.blockSignals(False)
        self._gain_text.setText(f"Gain {db:+d} dB")

    def _on_gain(self, db):
        self._auto.setChecked(False)
        self._player.gain_db = float(db)
        self._gain_text.setText(f"Gain {db:+d} dB")

    def _on_auto(self, on):
        self._player.auto = on

    def _on_method(self):
        self._show_agreement()
        if self._frozen:                         # nothing moves: color it once
            self._timeline.recolor()
            self._timeline.relabel()
            self._panel.show_held()

    def _on_denoise(self):
        self._denoiser.method = self._denoise.currentData()

    def _relearn(self):
        self._tissue.relearn_quiet()
        self._denoiser.forget()

    def _on_wavelet(self, on):
        self._wavelet.enabled = on
        self._timeline.show_wavelet(on)
        self._wav.setText("Wavelet: ON" if on else "Wavelet: OFF")

    def _on_freeze(self, on):
        self._frozen = on
        self._freeze.setText("▶ Live" if on else "❚❚ Freeze")
        now = self._timeline.hold() if on else None
        if now is not None:
            self._panel.hold(now)

    # --- replay -------------------------------------------------------------------
    def _on_replay(self):
        if self._replay.running:                          # button says "Stop"
            self._replay.stop()
            self._end_replay()
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a recording", "",
            "Recordings (raw_adc.npy signal.npy *.wav *.WAV)")
        if path:
            self.replay_file(path)

    def replay_file(self, path):
        self._replay_btn.setEnabled(False)

        def load():                    # reading and resampling can take a while
            try:
                recording = load_recording(path, self._store.rate)
            except Exception as exc:  # noqa: BLE001
                self._replay_failed.emit(f"{os.path.basename(path)}: {exc}")
                return
            labels, problem = [], ""
            try:
                labels = labels_of(path, self._store.rate)
            except Exception as exc:  # noqa: BLE001
                problem = str(exc)
            self._replay_ready.emit(recording, path, labels, problem)

        threading.Thread(target=load, daemon=True).start()

    def _start_replay(self, recording, path, labels, problem):
        self._replay_btn.setEnabled(True)
        self._replay_btn.setText("■ Stop replay")
        self._freeze.setChecked(False)
        if self._store.recorded_samples:           # never mix two sources in
            self._save.stop()                      # one recording
        self._store.source = self._replay.name     # the needle waits meanwhile
        self._tissue.new_session()
        self._denoiser.forget()
        self._origin = self._store.writer = self._replay.name
        self._replayed = (path, self._store.count)
        self._labels.load(labels, first=self._store.count)
        self._came_with_labels, self._lost = bool(labels), False
        self._scores = {}
        self._show_labels()
        self._player.another_source(volume_trim(recording.signal))
        self._replay.start(recording)
        self.statusBar().showMessage(f"Replaying {os.path.basename(path)}" + (
            f"   –   its labels cannot be read: {problem}" if problem else ""))

    def _end_replay(self):
        # if the needle is connected, its live signal would now push the replay
        # off the screen: hold the picture until the user presses "Live"
        self._draw()
        self._save.stop()                  # a recording ends with its source
        if self._needle.running:
            self._freeze.setChecked(True)
        self._store.source = None
        self._player.trim_db = 0.0
        self._replay_btn.setText(REPLAY_TEXT)
        self.statusBar().showMessage("Replay finished", 4000)
        self._keep_labels()

    def _keep_labels(self):
        """A recording was labeled while it was replayed: save that next to it?"""
        if self._replayed is None:
            return
        (path, first), self._replayed = self._replayed, None
        self._labels.release_all(self._store.count)
        self._show_hint()
        if not self._labels.changed:
            return
        parts = [(k, a - first, b - first) for k, a, b
                 in self._labels.parts(first, self._store.count)]
        table = labels_file(path)
        old = os.path.isfile(table)
        text = f"{len(parts)} label{'' if len(parts) == 1 else 's'}: " \
            + (", ".join(f"T{k}" for k, _, _ in parts) or "–") \
            + ("\n\nThey replace the labels that were saved before." if old else "")
        if (parts or old) and self._ask("Save your labels with this recording?", text):
            try:
                write_labels(table, parts, self._store.rate)
                self.statusBar().showMessage(f"Labels saved in {table}", 8000)
            except OSError as exc:
                QMessageBox.warning(self, "Labels not saved", str(exc))
        self._labels.changed = False

    def _ask(self, question, text):
        box = QMessageBox(QMessageBox.Icon.Question, "Labels", question, parent=self)
        box.setInformativeText(text)
        yes = box.addButton("Save labels", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Do not save", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def _show_replay_error(self, text):
        self._replay_btn.setEnabled(True)
        QMessageBox.warning(self, "Cannot replay this file", text)

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        self._replay.stop()
        self._keep_labels()                      # of a replay that is not over yet
        self._screen.stop()
        self._keys.on = False
        self._player.stop()
        self._needle.stop()
        self._denoiser.stop()
        self._wavelet.stop()
        self._tissue.stop()
        super().closeEvent(event)
