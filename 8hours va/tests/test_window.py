"""The whole app, run without a screen: replay a made-up session and look at
what the window shows."""
import os
import sys
import time
import wave

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

import main  # noqa: E402
import style  # noqa: E402
from config import SAMPLE_RATE  # noqa: E402
from fake_board import FS, FakeBoard, to_codes  # noqa: E402
from test_tissue import session  # noqa: E402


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


def write_session(path, plan):
    x, _ = session(plan)
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return x


def test_replay_record_and_freeze(app, tmp_path):
    path = str(tmp_path / "s.wav")
    x = write_session(path, [(None, 1.0), ("a", 0.8), (None, 0.6), ("b", 0.8),
                             (None, 0.8)])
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
        assert window._replay_btn.text() == "Replay a WAV…"
        ready, tissues = window._tissue.status()
        assert ready and sorted(tissues) == [1, 2]
        assert [s[0] for s in window._save._segments] == [0, 1, 0, 2, 0]
        assert window._store.get_recording().size == x.size
        # the picture ends where the signal ends, and shows both tissues
        now, _, labels, level = window._timeline._shown
        assert now == pytest.approx(window._store.count, abs=0.2 * SAMPLE_RATE)
        assert {1, 2} <= set(labels.tolist())
        assert np.isfinite(level).any()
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
        return sum(b - a for _, a, b in save._segments)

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
