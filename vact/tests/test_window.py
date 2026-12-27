"""The whole app, run without a screen: replay a made-up session and look at
what the window shows."""
import os
import sys
import time
import wave

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QShortcut  # noqa: E402
from PyQt6.QtWidgets import QApplication, QCheckBox, QSlider  # noqa: E402

import main  # noqa: E402
import save_system  # noqa: E402
import style  # noqa: E402
from config import AUDIO_GAIN_DB, AUDIO_GAIN_RANGE_DB, SAMPLE_RATE  # noqa: E402
from fake_board import FS, FakeBoard, to_codes  # noqa: E402
from test_tissue import session  # noqa: E402
from tissue_methods import METHODS  # noqa: E402


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    style.apply_theme(app)
    return app


def spin(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        app.processEvents()
        time.sleep(0.005)


def write_session(path, plan, pop_at=None):
    x, _ = session(plan)
    if pop_at is not None:                          # 2 ms, as loud as possible
        i = int(pop_at * SAMPLE_RATE)
        x[i:i + SAMPLE_RATE // 500] = 0.95
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return x


def test_replay_record_and_freeze(app, tmp_path):
    path = str(tmp_path / "s.wav")
    x = write_session(path, [(None, 1.0), ("a", 0.8), (None, 0.6), ("b", 0.8),
                             (None, 0.8)], pop_at=3.7)
    window = main.build()
    window.show()
    try:
        window._save._record.setChecked(True)
        assert not window._panel._new.isEnabled()        # locked while recording
        window.begin(path)
        spin(app, 8.0, lambda: window._store.count >= x.size)
        spin(app, 0.4)
        window._save._record.setChecked(False)
        assert window._panel._new.isEnabled()
        assert window._replay_btn.text() == "Replay a recording…"
        ready, tissues = window._tissue.status()
        assert ready and sorted(tissues) == [1, 2]
        assert list(window._save._segments) == list(METHODS)
        for segments in window._save._segments.values():
            assert [s[0] for s in segments] == [0, 1, 0, 2, 0]
        assert window._store.get_recording().size == x.size
        # what you see is the same signal, sample by sample, with less noise
        clean = window._timeline._store
        assert window._denoiser.method == "wavelet" and clean is not window._store
        assert 0 <= window._store.count - clean.count < 0.1 * SAMPLE_RATE
        a, b = int(1.2 * SAMPLE_RATE), int(1.7 * SAMPLE_RATE)      # in tissue a
        assert np.allclose(clean.read(a, b), window._store.read(a, b), atol=0.004)
        a, b = int(2.0 * SAMPLE_RATE), int(2.3 * SAMPLE_RATE)      # quiet
        assert clean.read(a, b).std() < 0.3 * window._store.read(a, b).std()
        # the picture ends where the signal ends, and shows both tissues
        now, _, labels, level = window._timeline._shown
        assert now == pytest.approx(window._store.count, abs=0.2 * SAMPLE_RATE)
        assert {1, 2} <= set(labels.tolist())
        assert np.isfinite(level).any()
        assert window._timeline._range < 1.0       # the pop does not count
        for i, method in enumerate(("wavelet", "gate", "wiener", "off")):
            window._denoise.setCurrentIndex(i)
            assert window._denoiser.method == method
            assert method in window._denoise.currentText().lower()
        window._freeze.setChecked(True)
        assert window._freeze.text() == "▶ Live"
        window._panel._new.click()
        assert window._tissue.status()[1] == {}
    finally:
        window.close()
    assert not window._needle.running


@pytest.mark.skipif(sys.platform == "win32", reason="no virtual serial port")
def test_a_recording_never_mixes_needle_and_replay(app, tmp_path):
    path = str(tmp_path / "s.wav")
    x = write_session(path, [(None, 1.0), ("a", 0.8), (None, 0.7)])
    x = x - x.mean()
    board = FakeBoard(to_codes(300.0 * np.random.RandomState(0).randn(2 * FS)),
                      loop=True).start()
    window = main.build()
    store, save = window._store, window._save

    def covered():                       # samples that have a line in tissues.csv
        return sum(b - a for _, a, b in save._segments["va"])

    try:
        window._sensor._port.addItem(board.port, board.port)
        window._sensor._port.setCurrentIndex(window._sensor._port.count() - 1)
        window.begin()
        spin(app, 5.0, lambda: store.count > 0.6 * SAMPLE_RATE)
        save._record.setChecked(True)
        spin(app, 0.5)
        window.replay_file(path)                     # ends the live recording
        spin(app, 5.0, lambda: window._replay.running)
        assert not store.recording and store.writer == "replay"
        assert store.get_raw_recording() is not None
        assert covered() == pytest.approx(store.recorded_samples, abs=1500)

        spin(app, 0.3)
        save._record.setChecked(True)                # now record the replay
        spin(app, 5.0, lambda: store.source is None)
        assert not store.recording and window._frozen
        rec = store.get_recording()
        assert store.get_raw_recording() is None
        assert np.allclose(rec, x[x.size - rec.size:], atol=1e-3)
        assert covered() == pytest.approx(rec.size, abs=1500)

        window._freeze.setChecked(False)             # back to the needle
        spin(app, 0.3)
        assert store.writer == "usb" and window._origin == "usb"
    finally:
        window.close()
        board.stop()


def test_switching_the_method(app, tmp_path):
    """One sound all the time, but then a method that sees two tissues in it is chosen:
    signal, list and saved files follow, also when the picture is frozen."""
    path = str(tmp_path / "s.wav")
    x = write_session(path, [(None, 1.0), ("a", 1.5), (None, 0.8)])
    window = main.build()
    window.show()
    try:
        assert window._panel._method.count() == len(METHODS) == 4
        assert window._panel._method.currentData() == window._tissue.method == "vact"
        for key in window._panel.findChildren(QShortcut):         # the keys 1 to 4
            key.activated.emit()
            k = int(key.key().toString())
            assert window._tissue.method == METHODS[k - 1]
        assert k == 4
        window._panel._method.setCurrentIndex(METHODS.index("va"))
        window._save._record.setChecked(True)
        window.begin(path)
        spin(app, 8.0, lambda: window._store.count >= x.size)
        spin(app, 0.4)
        simple = window._tissue._methods._simple["bayes"]
        half = np.flatnonzero(simple.labels == 1)[60:]
        simple.labels[half] = 2                  # as if it had seen another tissue
        now, first, before, level = window._timeline._shown
        assert set(before.tolist()) <= {-1, 0, 1}

        def choose(name):                        # -> labels on the screen, tissues listed
            window._panel._method.setCurrentIndex(METHODS.index(name))
            assert window._tissue.method == name
            if not window._frozen:
                spin(app, 0.15)
            return window._timeline._shown[2], list(window._panel._listed)

        after, listed = choose("bayes")
        assert {1, 2} <= set(after.tolist()) and listed == [1, 2]
        assert ((before > 0) == (after > 0)).all()
        assert window._tissue.status()[1][2][0] == pytest.approx(half.size / 100)
        assert choose("va")[1] == [1]
        assert set(window._save._segments) == set(METHODS)

        # frozen, and in the background the needle has begun a new session
        window._freeze.setChecked(True)
        window._tissue.new_session()
        colors, listed = choose("bayes")
        assert np.array_equal(colors, after) and listed == [1, 2]
        assert window._panel._now.text() == "Quiet"
        colors, listed = choose("va")
        assert np.array_equal(colors, before) and listed == [1]
        assert window._timeline._shown[:2] == (now, first)
        assert window._timeline._shown[3] is not None and level is not None
    finally:
        window.close()


def test_the_chosen_method_is_saved(app, tmp_path, monkeypatch):
    """All of them are kept when the recording stops, the one on the screen is saved."""
    window, started = main.build(), []
    monkeypatch.setattr(save_system._SaveThread, "start",
                        lambda self: started.append(self._args))
    try:
        window._save._segments = {m: [(k, 0, 9)] for k, m in enumerate(METHODS)}
        for k, method in enumerate(METHODS):
            window._panel._method.setCurrentIndex(k)
            window._save.save_to(str(tmp_path), np.zeros(9))
            sig, folder, segments, *_, name, labels, names = started[-1]
            assert segments == [(k, 0, 9)] and name.startswith(f"{k + 1}  ")
            assert labels == [] and names == {}
    finally:
        window.close()


def test_gain_slider(app):
    """It is the only slider. The hand wins over "Auto"."""
    window = main.build()
    try:
        assert window.findChildren(QSlider) == [window._gain]
        low, high = AUDIO_GAIN_RANGE_DB
        assert (window._gain.minimum(), window._gain.maximum()) == (low, high)
        assert window._gain.value() == window._player.gain_db == AUDIO_GAIN_DB
        assert not window._auto.isChecked() and not window._player.auto
        window._gain.setValue(12)
        assert window._player.gain_db == 12 and "+12 dB" in window._gain_text.text()

        window._auto.setChecked(True)
        assert window._player.auto
        window._player.gain_db = 41.3            # "Auto" has changed it
        window._draw()
        assert window._gain.value() == 41 and window._auto.isChecked()
        assert "+41 dB" in window._gain_text.text()
        window._gain.setValue(20)
        assert not window._auto.isChecked() and not window._player.auto
        window._draw()
        assert window._player.gain_db == 20
    finally:
        window.close()


def test_the_button_option_is_off_at_first(app):
    window = main.build()
    try:
        box, = [b for b in window.findChildren(QCheckBox) if "BOOT" in b.text()]
        assert not box.isChecked() and not window._tissue._by_button
        box.setChecked(True)
        assert window._tissue._by_button
    finally:
        window.close()
