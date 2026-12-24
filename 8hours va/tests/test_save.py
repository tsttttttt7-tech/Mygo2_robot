"""Save writes complete and correct files."""
import csv
import wave

import numpy as np
import pytest

from config import SAMPLE_RATE
from replay import load_for_platform, read_wav
from save_system import save_all


def make():
    rng = np.random.RandomState(0)
    x = 0.002 * rng.randn(3 * SAMPLE_RATE)
    x[SAMPLE_RATE:2 * SAMPLE_RATE] += 0.1 * rng.randn(SAMPLE_RATE)
    segments = [(0, 0, SAMPLE_RATE), (1, SAMPLE_RATE, 2 * SAMPLE_RATE),
                (0, 2 * SAMPLE_RATE, 3 * SAMPLE_RATE)]
    return x.astype(np.float32), segments


def test_everything_is_written(tmp_path):
    x, segments = make()
    raw = np.arange(100, dtype=np.uint16)
    text = save_all(x, str(tmp_path), segments, SAMPLE_RATE,
                    marks=[SAMPLE_RATE], raw=raw)
    assert "1 tissue" in text and "3.0 s" in text
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {"signal.wav", "signal.npy", "raw_adc.npy", "tissues.csv",
                     "marks.csv", "fft.png", "fft.csv", "scalogram.png",
                     "scalogram.csv", "timeline.png"}
    assert all(p.stat().st_size > 0 for p in tmp_path.iterdir())
    with wave.open(str(tmp_path / "signal.wav")) as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnframes() == x.size
    rows = list(csv.reader(open(tmp_path / "tissues.csv")))
    assert rows[2] == ["1.000", "2.000", "1.000", "1"]
    assert list(csv.reader(open(tmp_path / "marks.csv"))) == [["time_s"], ["1.000"]]
    assert np.array_equal(np.load(tmp_path / "raw_adc.npy"), raw)


def test_a_saved_recording_can_be_replayed(tmp_path):
    x, segments = make()
    save_all(x, str(tmp_path), segments, SAMPLE_RATE)
    back = load_for_platform(str(tmp_path / "signal.wav"))
    assert back.size == x.size
    assert np.abs(back - x).max() < 1e-3


@pytest.mark.parametrize("seconds", [0.0, 0.001, 0.05])
def test_very_short_recordings_do_not_crash(tmp_path, seconds):
    x = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
    text = save_all(x, str(tmp_path / "s"), [], SAMPLE_RATE)
    assert text.startswith("No samples" if x.size == 0 else "Saved")


@pytest.mark.parametrize("bits,kind", [(16, "<i2"), (32, "<i4")])
def test_reads_other_wavs(tmp_path, bits, kind):
    path = str(tmp_path / "a.wav")
    x = np.round(0.5 * np.sin(np.arange(4800) / 7.0) * 2 ** (bits - 1)).astype(kind)
    with wave.open(path, "w") as w:
        w.setnchannels(2)
        w.setsampwidth(bits // 8)
        w.setframerate(48000)
        w.writeframes(np.column_stack([x, 0 * x]).astype(kind).tobytes())
    rate, y = read_wav(path)
    assert rate == 48000 and np.allclose(y, x / 2.0 ** (bits - 1))
    assert load_for_platform(path).size == 4800 * SAMPLE_RATE // 48000


def test_not_a_wav(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"hello")
    with pytest.raises(ValueError):
        read_wav(str(path))
