"""Labels: holding and releasing keys, the table on the disk, and which recordings there
are. No window needed."""
import os

import numpy as np
import pytest

from config import LABEL_LEAST_MS, SAMPLE_RATE
from labels import (LiveLabels, find_recordings, labels_file, labels_of, read_labels,
                    write_labels)

SEC = SAMPLE_RATE


def hold(labels, tissue, start, end):
    labels.press(tissue, start * SEC)
    labels.release(tissue, end * SEC)


def seconds(labels, first=0, last=99):
    return [(k, a / SEC, b / SEC) for k, a, b in labels.parts(first * SEC, last * SEC)]


def test_a_label_lasts_as_long_as_the_key_is_down():
    it = LiveLabels()
    assert it.now is None and not it.any and it.parts(0, 99 * SEC) == []
    it.press(1, 1 * SEC)
    assert it.now == 1 and seconds(it, last=3) == [(1, 1, 3)]       # goes on until now
    it.release(1, 4 * SEC)
    assert it.now is None and seconds(it) == [(1, 1, 4)]
    hold(it, 3, 6, 7)
    assert seconds(it) == [(1, 1, 4), (3, 6, 7)]
    assert seconds(it, 2, 6.5) == [(1, 2, 4), (3, 6, 6.5)]          # only what is asked for


def test_the_next_key_may_go_down_before_the_last_one_is_up():
    it = LiveLabels()
    it.press(1, 1 * SEC)
    it.press(2, 2 * SEC)                         # T2 begins, so T1 ends
    it.release(1, 2.2 * SEC)
    assert it.now == 2
    it.release(2, 3 * SEC)
    assert seconds(it) == [(1, 1, 2), (2, 2, 3)]

    it.press(1, 5 * SEC)
    it.press(2, 6 * SEC)
    it.release(2, 7 * SEC)                       # the 1 is still down: T1 goes on
    assert it.now == 1
    it.release(1, 8 * SEC)
    assert seconds(it)[2:] == [(1, 5, 6), (2, 6, 7), (1, 7, 8)]


def test_mistakes():
    it = LiveLabels()
    hold(it, 5, 1.0, 1.0 + 0.5 * LABEL_LEAST_MS / 1000)             # only touched
    assert not it.any
    it.release(4, 2 * SEC)                                          # was never pressed
    hold(it, 1, 3, 4)
    hold(it, 2, 3.5, 5)                          # begins before the last one has ended
    assert seconds(it) == [(1, 3, 4), (2, 4, 5)]
    assert it.undo() == 2 and it.undo() == 1 and it.undo() is None
    assert not it.any
    it.press(1, 6 * SEC)
    it.press(1, 7 * SEC)                         # nobody told us that it was released
    it.release_all(8 * SEC)
    assert it.now is None and seconds(it) == [(1, 6, 7), (1, 7, 8)]


def test_new_labels_replace_the_saved_ones_from_there_on():
    it = LiveLabels()
    it.load([(1, 1 * SEC, 3 * SEC), (2, 3 * SEC, 6 * SEC), (3, 7 * SEC, 9 * SEC)], 10 * SEC)
    assert it.any and not it.changed and len(seconds(it)) == 3
    assert seconds(it)[0] == (1, 11, 13)
    hold(it, 4, 15, 18)
    assert it.changed
    assert seconds(it) == [(1, 11, 13), (2, 13, 15), (4, 15, 18)]
    it.clear()
    assert not it.any and not it.changed


def test_undo_in_a_replay_deletes_what_was_seen_last():
    it = LiveLabels()
    it.load([(1, 1 * SEC, 3 * SEC), (2, 3 * SEC, 6 * SEC), (3, 7 * SEC, 9 * SEC)])
    assert it.undo(0.5 * SEC) is None and not it.changed
    assert it.undo(4 * SEC) == 2 and it.changed          # T3 has not been on screen yet:
    assert seconds(it) == [(1, 1, 3)]                    # it goes like with a new label
    hold(it, 5, 4, 5)
    assert it.undo(8 * SEC) == 5


# --- the table ------------------------------------------------------------------------
def test_the_table_comes_back_as_it_was(tmp_path):
    path = str(tmp_path / "labels.csv")
    parts = [(1, 77240, 180000), (2, 184800, 338000)]
    write_labels(path, parts)
    assert open(path).read().splitlines() == \
        ["start_s,end_s,tissue", "1.931,4.500,T1", "4.620,8.450,T2"]
    back = read_labels(path)
    assert [p[0] for p in back] == [1, 2]
    assert np.allclose([p[1:] for p in back], [p[1:] for p in parts], atol=0.001 * SEC)
    assert os.listdir(tmp_path) == ["labels.csv"]                   # nothing left over


def test_a_table_changed_in_a_spreadsheet(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("start_s;end_s;tissue\r\n4,5;8,45;T2\r\n1,93;4,5;t1\r\n;;\r\n",
                    encoding="utf-8-sig")
    assert read_labels(str(path)) == [(1, int(1.93 * SEC), int(4.5 * SEC)),
                                      (2, int(4.5 * SEC), int(8.45 * SEC))]


@pytest.mark.parametrize("row, where", [
    ("1,2,rubber", "row 2"), ("1,2", "row 2"), ("a,2,T1", "row 2"), ("2,1,T1", "row 2"),
    ("1,2,T0", "row 2"), ("1,3,T1\n2,4,T2", "two labels")])
def test_a_wrong_table_says_where(tmp_path, row, where):
    path = tmp_path / "labels.csv"
    path.write_text("start_s,end_s,tissue\n" + row + "\n")
    with pytest.raises(ValueError, match=where):
        read_labels(str(path))


def test_which_recordings_are_there(tmp_path):
    for name in ("b/raw_adc.npy", "b/signal.npy", "b/signal.wav", "b/signal_clean.wav",
                 "b/scalogram.png", "c/signal.wav", "knee.WAV", ".venv/x.wav", "demo/y.wav"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"")
    found = [os.path.relpath(p, tmp_path) for p in find_recordings(str(tmp_path))]
    assert found == ["knee.WAV", os.path.join("b", "raw_adc.npy"),
                     os.path.join("c", "signal.wav")]
    assert labels_file("/x/b/raw_adc.npy") == os.path.join("/x/b", "labels.csv")
    assert labels_file("/x/b/signal.wav") == os.path.join("/x/b", "labels.csv")
    assert labels_file("/x/knee.WAV") == os.path.join("/x", "knee.labels.csv")
    recording = str(tmp_path / "b" / "raw_adc.npy")
    assert labels_of(recording) == []
    write_labels(labels_file(recording), [(1, 0, SEC)])
    assert labels_of(recording) == [(1, 0, SEC)]
