"""Runs the clustering over a whole recording at once, as fast as the computer can.

It does the same as the live chain (tissue_worker.py), frame by frame, only without waiting
for the needle. Used to compare the methods with labels, and to look for better settings.
"""
from typing import NamedTuple

import numpy as np

from config import MAINS_HZ, SAMPLE_RATE, TISSUE_FRAME_MS, VIEW_DELAY_MS
from tissue_features import FeatureExtractor, measure_frame_noise
from tissue_methods import METHODS, TissueMethods
from tissue_tracker import TissueTracker
from tissue_worker import TissueWorker

LATE = int(round(VIEW_DELAY_MS / TISSUE_FRAME_MS))       # a moment is shown so many frames
#                                                          after it was heard
_noise = {}


class Heard(NamedTuple):
    """What a recording gives for every frame of the clustering."""
    levels: np.ndarray         # loudness of every band
    lost: np.ndarray           # was the converter at its limit?
    slow: np.ndarray           # the slow part: the force of the hand (NaN = not known)
    times: np.ndarray          # the middle of the frame (s)


class Said(NamedTuple):
    """What a method says about every frame."""
    end: np.ndarray            # after the last pause
    live: np.ndarray           # at the moment when it appeared on the screen


def listen(recording, rate=SAMPLE_RATE):
    """recording: from replay.load_recording()."""
    extract = FeatureExtractor(rate)
    levels = extract.process(recording.signal)
    end = (np.arange(len(levels)) + 1) * extract.hop

    def average(x, length, missing):
        """... over the last samples of every frame"""
        if x is None:
            return np.full(end.size, missing)
        total = np.r_[0.0, np.cumsum(x, dtype=float)]
        return (total[end] - total[np.maximum(end - length, 0)]) / length

    mains = int(round(rate / (MAINS_HZ or 50.0)))
    slow = average(recording.slow, mains, np.nan)
    slow[end < mains] = np.nan                           # not a whole period yet
    lost = average(recording.cut, extract.window, 0.0) > TissueWorker.CUT_SHARE
    return Heard(levels, lost, slow, (end - extract.window / 2.0) / rate)


def frame_noise(rate=SAMPLE_RATE):
    if rate not in _noise:
        _noise[rate] = measure_frame_noise(rate)
    return _noise[rate]


def run(heard, settings=None, methods=METHODS, rate=SAMPLE_RATE, known=None):
    """-> {method: Said}. settings: {name in config.py: value} to try other values. known:
    tissues that VACT was taught (nobody else uses them)."""
    alone = tuple(methods) == ("va",)
    it = TissueTracker(frame_noise(rate), settings=settings) if alone \
        else TissueMethods(frame_noise(rate), settings=settings, known=known)
    n = len(heard.levels)
    live = {m: np.zeros(n, int) for m in methods}

    def of(method):
        return it.labels if alone else it.labels(method)

    for t in range(n):
        slow = heard.slow[t]
        it.step(heard.levels[t], bool(heard.lost[t]), None if np.isnan(slow) else slow)
        if t >= LATE:
            for m in methods:
                live[m][t - LATE] = _label(it, m, t - LATE, alone)
    out = {}
    for m in methods:
        end = np.maximum(np.asarray(of(m)[:n], int), 0)
        live[m][max(0, n - LATE):] = end[max(0, n - LATE):]
        out[m] = Said(end, np.maximum(live[m], 0))
    return out


def _label(it, method, frame, alone):
    """The label of one frame, without copying all of them."""
    va = it if alone else it.va
    label = va.labels[frame]
    if method == "va" or label <= 0:
        return label
    return it._simple[method].labels[frame]
