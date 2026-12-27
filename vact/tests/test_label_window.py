"""Labeling in the window: hold a number key while the signal is running."""
import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, Qt  # noqa: E402
from PyQt6.QtGui import QKeyEvent  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

import main  # noqa: E402
from config import LABEL_LATE_MS, SAMPLE_RATE  # noqa: E402
from fake_board import FS, FakeBoard, to_codes  # noqa: E402
from labels import read_labels, write_labels  # noqa: E402
from test_window import app, spin, write_session  # noqa: E402, F401

LATE = LABEL_LATE_MS / 1000.0


@pytest.fixture
def window(app):  # noqa: F811
    window = main.build()
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    yield window
    window.close()


def key(window, kind, code, text="", again=False):
    """What the system sends: to the part of the window that has the focus."""
    event = QKeyEvent(getattr(QEvent.Type, "Key" + kind), code,
                      Qt.KeyboardModifier.NoModifier, text, again)
    QApplication.sendEvent(QApplication.focusWidget() or window, event)


def press(window, number):
    key(window, "Press", Qt.Key(48 + number), str(number))


def release(window, number):
    key(window, "Release", Qt.Key(48 + number), str(number))


def seconds(window, first=0):
    return [(k, round((a - first) / SAMPLE_RATE, 2), round((b - first) / SAMPLE_RATE, 2))
            for k, a, b in window._labels.parts(0, window._store.count)]


@pytest.mark.skipif(sys.platform == "win32", reason="no virtual serial port")
def test_labels_of_a_live_recording_are_saved_and_come_back(app, window,  # noqa: F811
                                                            tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: said.append(a[2]))
    board = FakeBoard(to_codes(300.0 * np.random.RandomState(0).randn(2 * FS)),
                      loop=True).start()
    store = window._store
    try:
        window._sensor._port.addItem(board.port, board.port)
        window._sensor._port.setCurrentIndex(window._sensor._port.count() - 1)
        window.begin()
        spin(app, 6.0, lambda: store.count > 0.6 * SAMPLE_RATE)
        assert not window._timeline._p0.isVisible()
        window._label.setChecked(True)
        assert window._timeline._p0.isVisible() and "Hold 1" in window._hint.text()

        press(window, 3)                                 # nobody records this
        assert "Record" in window._hint.text()
        spin(app, 0.3)
        release(window, 3)
        window._save._record.setChecked(True)
        assert "Hold 1" in window._hint.text()
        spin(app, 0.5)

        times = []
        for number in (1, 2):
            times.append(store.count)
            press(window, number)
            assert window._panel._held_name.text() == f"T{number}"
            spin(app, 0.7)
            times.append(store.count)
            release(window, number)
        assert window._panel._held_name.text() == "–"
        box, text = window._timeline._boxes[-1]
        assert box.isVisible() and text.textItem.toPlainText() == "T2"
        spin(app, 0.4)
        window._save._record.setChecked(False)
        start = store.rec_start
        folder = str(tmp_path / "saved")
        window._save.save_to(folder, store.get_recording())
        spin(app, 40.0, lambda: bool(said))
        assert "Your labels: T1, T2" in said[0]
        saved = read_labels(os.path.join(folder, "labels.csv"))
        assert [k for k, _, _ in saved] == [1, 2]
        wanted = [t - start - LATE * SAMPLE_RATE for t in times]
        got = [x for _, a, b in saved for x in (a, b)]
        assert np.allclose(got, wanted, atol=0.05 * SAMPLE_RATE)

        window._label.setChecked(False)                  # replay it: they are shown again
        window.replay_file(os.path.join(folder, "raw_adc.npy"))
        spin(app, 8.0, lambda: window._replay.running)
        first = window._replayed[1]
        assert window._timeline._p0.isVisible() and window._labels.any
        parts = window._labels.parts(0, first + 60 * SAMPLE_RATE)
        assert [(k, a - first, b - first) for k, a, b in parts] == saved
        spin(app, 8.0, lambda: not window._replay.running)
        spin(app, 0.2)
        assert not window._labels.changed                # so nobody was asked anything
    finally:
        board.stop()


def test_the_keys_are_labels_only_while_labeling(app, window):  # noqa: F811
    count = [SAMPLE_RATE]

    def go(sec):
        count[0] += int(sec * SAMPLE_RATE)
        window._store.count = count[0]

    go(0)
    press(window, 1)
    assert not window._labels.any and all(k.isEnabled() for k in window._panel._keys)
    window._label.setChecked(True)
    assert not any(k.isEnabled() for k in window._panel._keys)
    press(window, 1)
    for _ in range(5):                                   # the key is being held down
        go(0.1)
        key(window, "Release", Qt.Key.Key_1, "1", again=True)
        key(window, "Press", Qt.Key.Key_1, "1", again=True)
    go(0.5)
    release(window, 1)
    assert seconds(window) == [(1, 0.85, 1.85)]          # moved back by the reaction time
    assert window._tissue.method == "vact"

    go(1)
    key(window, "Press", 0x0662, "٢")                    # an Arabic 2
    go(1)
    key(window, "Release", 0x0662)
    assert seconds(window)[1:] == [(2, 2.85, 3.85)]
    key(window, "Press", Qt.Key.Key_9, "9")              # there are only 8 colors
    assert window._labels.now is None

    go(1)
    press(window, 4)
    go(1)
    QApplication.sendEvent(window, QEvent(QEvent.Type.WindowDeactivate))
    assert window._labels.now is None                    # somebody went to another program
    assert seconds(window)[2:] == [(4, 4.85, 5.85)]
    key(window, "Press", Qt.Key.Key_Backspace)
    assert [p[0] for p in seconds(window)] == [1, 2]

    go(1)
    press(window, 5)
    go(1)
    window._label.setChecked(False)                      # switched off with a key down
    assert window._labels.now is None and len(seconds(window)) == 3
    assert not window._timeline._p0.isVisible()
    assert window._label.text() == "Label: OFF" and window._hint.text() == ""


def test_label_an_old_recording_while_it_is_replayed(app, window, tmp_path):  # noqa: F811
    path = str(tmp_path / "old.wav")
    x = write_session(path, [(None, 1.0), ("a", 1.2), (None, 0.8)])
    table, asked = str(tmp_path / "old.labels.csv"), []

    def replay(answer, hold=True):
        monkey = window._ask
        window._ask = lambda question, text: (asked.append(text), answer)[1]
        window.replay_file(path)
        spin(app, 8.0, lambda: window._replay.running)
        first = window._replayed[1]
        if hold:
            spin(app, 5.0, lambda: window._playhead.now() - first > 1.15 * SAMPLE_RATE)
            press(window, 1)
            spin(app, 5.0, lambda: window._playhead.now() - first > 2.35 * SAMPLE_RATE)
            release(window, 1)
        spin(app, 8.0, lambda: not window._replay.running and window._replayed is None)
        spin(app, 0.8)
        window._ask = monkey

    window._label.setChecked(True)
    replay(answer=False)
    assert asked == ["1 label: T1"] and not os.path.exists(table)

    replay(answer=True)
    (tissue, a, b), = read_labels(table)                 # as it was heard: 1.0 to 2.2 s
    assert tissue == 1 and a / SAMPLE_RATE == pytest.approx(1.0, abs=0.06)
    assert b / SAMPLE_RATE == pytest.approx(2.2, abs=0.06)
    assert window._scores["va"].right > 0.95 and window._scores["va"].same == {1: 1}
    assert window._panel._agree["va"].text() in ("96 %", "97 %", "98 %", "99 %", "100 %")
    assert window._panel._names[1].text() == "Tissue 1 = T1"

    write_labels(table, [(2, 0, x.size)])                # wrong ones, from somebody else
    before = open(table).read()
    replay(answer=True, hold=False)                      # nothing was changed: no question
    assert len(asked) == 2 and open(table).read() == before
    assert window._scores["va"].wrong and window._timeline.wrong
    assert any(box.isVisible() for box in window._timeline._red)
    replay(answer=True)
    assert "replace" in asked[-1]
    assert [k for k, _, _ in read_labels(table)] == [2, 1]

    open(table, "w").write("start_s,end_s,tissue\n1,2,liver\n")      # a damaged table
    window.replay_file(path)
    spin(app, 8.0, lambda: window._replay.running)
    assert "row 2" in window.statusBar().currentMessage()
    assert not window._labels.any


def test_labels_in_a_frozen_picture(app, window, tmp_path):  # noqa: F811
    path = str(tmp_path / "s.wav")
    write_session(path, [(None, 1.0), ("a", 1.0), (None, 0.8)])
    write_labels(str(tmp_path / "s.labels.csv"), [(3, int(1.0 * SAMPLE_RATE),
                                                   int(2.0 * SAMPLE_RATE))])
    window.replay_file(path)
    spin(app, 8.0, lambda: window._replay.running)
    spin(app, 8.0, lambda: not window._replay.running)
    spin(app, 1.0)
    window._freeze.setChecked(True)
    box, text = window._timeline._boxes[0]
    assert box.isVisible() and text.textItem.toPlainText() == "T3"
    assert window._panel._names[1].text() == "Tissue 1 = T3"
    window._label.setChecked(True)
    assert window._panel._names[1].text() == "Tissue 1 = T3"         # still there
    key(window, "Press", Qt.Key.Key_Backspace)
    assert not box.isVisible() and not window._labels.any


def test_closing_the_window_does_not_lose_labels(app, tmp_path):  # noqa: F811
    path = str(tmp_path / "s.wav")
    write_session(path, [(None, 1.0), ("a", 3.0), (None, 0.8)])
    window = main.build()
    window._ask = lambda question, text: True
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    window._label.setChecked(True)
    window.replay_file(path)
    spin(app, 8.0, lambda: window._replay.running)
    spin(app, 1.2)
    press(window, 6)
    spin(app, 0.6)
    window.close()                                       # in the middle, with a key down
    (tissue, a, b), = read_labels(str(tmp_path / "s.labels.csv"))
    assert tissue == 6 and 0.4 * SAMPLE_RATE < b - a < 1.2 * SAMPLE_RATE
