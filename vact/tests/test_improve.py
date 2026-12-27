"""Looking for better settings: nothing may look better just by luck."""
import os

import numpy as np
import pytest

import config as cfg
import improve
from labels import write_labels
from save_system import _write_wav
from test_tissue import session
from tissue_methods import METHODS


def test_the_choice_never_sees_the_recording_it_is_tested_on():
    #                    recording:  0    1    2
    values = np.array([[0.5, 0.5, 0.5],          # as they are
                       [1.0, 0.4, 0.4],          # only good for recording 0
                       [0.6, 0.6, 0.0]])         # not good for recording 2
    best, others = improve.choose(values)
    assert best == 1                             # 1.8 altogether
    assert others.tolist() == [0, 1, 1]          # without recording 0, try 1 is no good
    assert improve.choose(np.ones((4, 5)))[0] == 0      # no better: as they are


def test_when_is_it_better():
    n = cfg.IMPROVE_ENOUGH

    def tried(*gains):                           # one other setting
        return improve.verdict([np.full(len(gains), 0.5), 0.5 + np.array(gains)])

    assert not tried(*[0.2] * (n - 1))[0] and "not enough" in tried(*[0.2] * (n - 1))[1]
    assert tried(*[0.05, 0.03] * n)[0]
    assert not tried(*[0.0] * n)[0]
    assert not tried(*[0.005] * n)[0]                               # too small
    assert not tried(*[-0.05, 0.03] * n)[0]
    assert not tried(0.6, *[-0.01] * (n - 1))[0]                    # one lucky recording
    # a try that ruins everything must not hide a good one
    values = np.full((3, n), 0.8)
    values[1] += 0.03
    values[2] -= np.linspace(0.1, 0.7, n)
    assert improve.verdict(values)[0]


def test_pure_luck_is_not_taken_for_better():
    """80 settings that are all equally good, 12 recordings: the best one looks clearly
    better, but nearly always the answer must be no."""
    dice, wrong, looks = np.random.RandomState(1), 0, []
    for _ in range(300):
        values = 0.8 + 0.08 * dice.randn(81, 12)
        best, _ = improve.choose(values)
        looks.append((values[best] - values[0]).mean())
        wrong += improve.verdict(values)[0]
    assert np.mean(looks) > 0.04                 # this is what one would fall for
    assert wrong / 300 < 0.06


def test_a_real_gain_is_found():
    dice = np.random.RandomState(2)
    found = 0
    for _ in range(50):
        values = 0.8 + 0.03 * dice.randn(81, 20)
        values[17] += 0.08
        found += improve.choose(values)[0] == 17 and improve.verdict(values)[0]
    assert found > 45


@pytest.mark.parametrize("method", METHODS)
def test_what_is_tried(method):
    limits = cfg.IMPROVE_SETTINGS[method]
    for name, (low, high) in limits.items():
        assert low <= getattr(cfg, name) <= high, name              # the usual value
    tried = improve.combinations(method, 50)
    assert tried[0] == {} and len(tried) == 51
    assert tried == improve.combinations(method, 50)                # repeatable
    assert all(1 <= len(t) <= 4 for t in tried[1:])
    for t in tried:
        for name, value in t.items():
            low, high = limits[name]
            assert 0.94 * low <= value <= 1.06 * high               # rounded


def test_the_whole_way(tmp_path, capsys):
    """Two made-up recordings, one of them with a broken table next to a third one."""
    for k, plan in enumerate(([(None, 1.0), ("a", 1.0), (None, 0.8)],
                              [(None, 1.0), ("b", 0.8), (None, 0.6), ("a", 0.8),
                               (None, 0.6)])):
        x, _ = session(plan)
        path = str(tmp_path / f"r{k}.wav")
        _write_wav(path, x, cfg.SAMPLE_RATE)
        at, parts = 0.0, []
        for name, sec in plan:
            if name:
                parts.append(("ab".index(name) + 1, int(at * cfg.SAMPLE_RATE),
                              int((at + sec) * cfg.SAMPLE_RATE)))
            at += sec
        write_labels(path.replace(".wav", ".labels.csv"), parts)
    _write_wav(str(tmp_path / "broken.wav"), x, cfg.SAMPLE_RATE)
    (tmp_path / "broken.labels.csv").write_text("start_s,end_s,tissue\n1,2,liver\n")
    before = sorted(os.listdir(tmp_path))

    improve.main([str(tmp_path), "--check"])
    text = capsys.readouterr().out
    assert "2 labeled recordings with 3 labels" in text and "broken" in text
    assert "r0.wav" in text and "Bayesian" in text and "Looking for" not in text

    better, _ = improve.improve(improve.load_cases(str(tmp_path), lambda text: None), "va",
                                tries=3, workers=2)
    text = capsys.readouterr().out
    assert not better and "keep the settings as they are" in text
    assert "not enough" in text and "Best of 3 tries" in text
    assert sorted(os.listdir(tmp_path)) == before                   # it changes nothing

    improve.main([str(tmp_path / "nothing here")])
    assert "0 labeled recordings" in capsys.readouterr().out
