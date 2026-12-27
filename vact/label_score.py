"""How well does a method agree with the labels of a person?

A method numbers the tissues in the order in which it meets them, a person may have used
other numbers. So every tissue of the method is matched with at most one label first, in the
way that fits best. Then:

    right      share of the labeled time with the right color, that is, with the tissue
               that belongs to the label. If one tissue got two numbers, only one of them can
               be right. If two tissues share a number, it is right for only one of them
    borders    how many of the borders between two layers were found ...
    false      ... and how many were seen inside one layer, where there is none

Time without a label does not count. Moments close to the beginning and the end of a label
do not count either: nobody presses a key that exactly.
"""
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import LABEL_EDGE_MS, LABEL_GAP_MS, LABEL_NEAR_MS


class Score(NamedTuple):
    right: float           # 0 to 1
    found: int             # borders found ...
    borders: int           # ... of so many
    false: int
    seconds: float         # so much labeled time was compared
    same: dict             # tissue of the method -> label it belongs to
    wrong: list            # where the method shows something else: [(start, end), ...] (s)


def compare(parts, numbers, times):
    """parts: [(label, start, end), ...] in seconds. numbers: what the method says about
    every frame (0 or less = no contact). times: the middle of every frame (s). Returns a
    Score, or None if there is nothing to compare."""
    numbers, times = np.maximum(np.asarray(numbers, int), 0), np.asarray(times, float)
    edge, names = LABEL_EDGE_MS / 1000.0, sorted({p[0] for p in parts})
    truth = np.zeros(times.size, int)                    # 0 = does not count
    for name, a, b in parts:
        truth[(times >= a + edge) & (times < b - edge)] = 1 + names.index(name)
    use = truth > 0
    if not use.any():
        return None
    table = np.zeros((len(names), max(2, int(numbers.max()) + 1)))
    np.add.at(table, (truth[use] - 1, numbers[use]), 1.0)
    both = table[:, 1:]                                  # label x tissue, in frames
    i, j = linear_sum_assignment(-both)
    same = {int(q) + 1: names[p] for p, q in zip(i, j) if both[p, q] > 0}
    wanted = np.zeros(len(names) + 1, int)               # label -> tissue
    wanted[[1 + names.index(name) for name in same.values()]] = list(same)
    wrong = use & (numbers != wanted[truth]) | use & (numbers == 0)
    step = float(np.median(np.diff(times))) if times.size > 1 else 0.0
    edges = np.flatnonzero(np.diff(np.r_[False, wrong, False]))
    return Score(float(both[i, j].sum() / table.sum()), *_borders(parts, numbers, times),
                 float(table.sum() * step), same,
                 [(float(times[a] - step / 2.0), float(times[b - 1] + step / 2.0))
                  for a, b in zip(edges[::2], edges[1::2])])


def _borders(parts, numbers, times):
    near, gap = LABEL_NEAR_MS / 1000.0, LABEL_GAP_MS / 1000.0
    # from one layer to the next: (end of the first, beginning of the second). With a long
    # break in between, the needle was in the air
    real = [(p[2], q[1]) for p, q in zip(parts, parts[1:])
            if p[0] != q[0] and q[1] - p[2] <= gap]
    # the same for the method: it may be silent for a moment in between
    edge = np.flatnonzero(np.diff(np.r_[-1, numbers, -1]))
    heard = [(numbers[a], times[a], times[b - 1]) for a, b in zip(edge[:-1], edge[1:])
             if numbers[a] > 0]
    seen = [(p[2], q[1]) for p, q in zip(heard, heard[1:]) if p[0] != q[0]]
    found = sum(any(r[0] <= s[1] + near and s[0] <= r[1] + near for s in seen)
                for r in real)
    false = sum(any(a + near < s[0] and s[1] < b - near for _, a, b in whole(parts))
                for s in seen)
    return found, len(real), false


def whole(parts):
    """The same label twice, with only a short break in between, is one layer."""
    out = []
    for name, a, b in parts:
        if out and out[-1][0] == name and a - out[-1][2] <= LABEL_GAP_MS / 1000.0:
            out[-1] = (name, out[-1][1], b)
        else:
            out.append((name, a, b))
    return out
