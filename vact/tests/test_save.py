"""Save writes complete and correct files."""
import csv
import wave

import numpy as np
import pytest

from config import SAMPLE_RATE, USB_FULL_SCALE_MV
from fake_board import FS, to_codes
from replay import load_for_platform, load_recording, read_wav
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


def test_denoised_files(tmp_path):
    """The denoised signal is saved next to the original one."""
    x, segments = make()
    save_all(x, str(tmp_path), segments, SAMPLE_RATE, denoise="wavelet")
    assert np.array_equal(np.load(tmp_path / "signal.npy"), x)
    clean = np.load(tmp_path / "signal_clean.npy")
    assert clean.size == x.size and (tmp_path / "signal_clean.wav").exists()
    quiet = slice(SAMPLE_RATE // 5, SAMPLE_RATE * 4 // 5)
    loud = slice(SAMPLE_RATE * 6 // 5, SAMPLE_RATE * 9 // 5)
    assert clean[quiet].std() < 0.2 * x[quiet].std()
    assert (clean - x)[loud].std() < 0.05 * x[loud].std()     # still the tissue


def test_replay_of_what_the_board_sent(tmp_path):
    """raw_adc.npy goes through the same filters as the live signal."""
    t = np.arange(3 * FS) / FS
    mv = 100.0 * np.sin(2 * np.pi * 1030 * t) + 300.0 * np.sin(2 * np.pi * 0.5 * t)
    mv[2 * FS:2 * FS + 800] = 5000.0                   # saturated for 10 ms
    np.save(tmp_path / "raw_adc.npy", to_codes(mv))
    recording = load_recording(str(tmp_path / "raw_adc.npy"))
    x, cut = recording.signal, recording.cut
    assert x.size == cut.size == mv.size * SAMPLE_RATE // FS
    assert cut.sum() == 400 and cut[2 * SAMPLE_RATE:2 * SAMPLE_RATE + 400].all()
    middle = x[SAMPLE_RATE:2 * SAMPLE_RATE - 400]
    assert abs(middle.mean()) < 1e-3                   # the slow force is gone,
    slow = recording.slow[::SAMPLE_RATE // 50]         # but not forgotten
    assert slow.size == 150 and np.ptp(slow[:95]) > 500.0 / USB_FULL_SCALE_MV
    np.save(tmp_path / "signal.npy", x)
    assert np.array_equal(load_for_platform(str(tmp_path / "signal.npy")), x)
    np.save(tmp_path / "other.npy", np.zeros((3, 3)))
    with pytest.raises(ValueError):
        load_recording(str(tmp_path / "other.npy"))


@pytest.mark.parametrize("seconds", [0.0, 0.001, 0.05])
def test_very_short_recordings_do_not_crash(tmp_path, seconds):
    x = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
    text = save_all(x, str(tmp_path / "s"), [], SAMPLE_RATE, denoise="wavelet")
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
