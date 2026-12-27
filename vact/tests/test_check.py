"""check_recordings.py: finds what makes recordings useless for teaching."""
import numpy as np
from scipy.signal import resample_poly

from check_recordings import check, main, missing
from config import SAMPLE_RATE, USB_FULL_SCALE_MV
from labels import write_labels
from test_tissue import session


def save(folder, order, seed, air=1.0, labels=True, raw=False, gain=1.0, late=0.0):
    """One insertion through several layers, saved like the app does it."""
    folder.mkdir()
    x, _ = session([(None, air)] + [(k, 1.2) for k in order] + [(None, 0.8)], seed)
    x = np.asarray(x) * gain
    if raw:
        mv = resample_poly(x, 2, 1) * USB_FULL_SCALE_MV
        codes = np.clip(np.round(1850 + mv * 4095 / 3100), 0, 4095).astype(np.uint16)
        np.save(folder / "raw_adc.npy", codes)
    else:
        np.save(folder / "signal.npy", x.astype(np.float32))
    if labels:
        write_labels(str(folder / "labels.csv"),
                     [("ab".index(k) + 1, int((air + late + 1.2 * i) * SAMPLE_RATE),
                       int((air + late + 1.2 * (i + 1)) * SAMPLE_RATE))
                      for i, k in enumerate(order)])
    return str(folder / ("raw_adc.npy" if raw else "signal.npy"))


def says(checked, text):
    return any(text in problem for problem in checked.problems)


def test_a_good_recording(tmp_path):
    got = check(save(tmp_path / "one", "ab", 1))
    assert got.usable and got.order == ["T1", "T2"]
    assert got.noticed > 0.9 and got.sound > 0.9 and got.clipped == 0
    assert len(got.problems) == 1 and says(got, "no raw_adc.npy")


def test_what_is_wrong_is_said(tmp_path):
    assert says(check(save(tmp_path / "a", "ab", 1, labels=False)), "no labels")
    assert says(check(save(tmp_path / "b", "ab", 1, air=0.2)), "s of air")
    assert says(check(save(tmp_path / "c", "ab", 1, late=2.2)), "noticed in only")
    assert says(check(save(tmp_path / "d", "ab", 1, late=60.0)), "outside")
    (tmp_path / "a" / "labels.csv").write_text("start_s,end_s,tissue\n2,1,T1\n")
    assert says(check(str(tmp_path / "a" / "signal.npy")), "cannot be read")


def test_a_signal_that_is_too_strong(tmp_path):
    assert not says(check(save(tmp_path / "a", "ab", 1, raw=True)), "too strong")
    loud = check(save(tmp_path / "b", "ab", 1, raw=True, gain=60.0))
    assert says(loud, "too strong") and not says(loud, "no raw_adc.npy")


def test_the_order_of_the_tissues(tmp_path):
    same = [check(save(tmp_path / f"s{i}", "ab", i)) for i in range(3)]
    assert any("T1 is always the first" in line for line in missing(same))
    assert any("T2 is never the first" in line for line in missing(same))
    mixed = same + [check(save(tmp_path / "m", "ba", 5))]
    assert not any("the first tissue" in line for line in missing(mixed))
    assert any("at least 3" in line for line in missing(same[:2]))


def test_the_program(tmp_path, capsys):
    main([str(tmp_path)])
    assert "No recordings" in capsys.readouterr().out
    for i, order in enumerate(("ab", "ba", "ab")):
        save(tmp_path / f"r{i}", order, i)
    main(["--names", "apple,squishy", str(tmp_path)])
    out = capsys.readouterr().out
    assert "r1/signal.npy: squishy, apple" in out and "Next: python teach.py" in out
