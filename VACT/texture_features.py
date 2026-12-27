"""What VACT sees in the wavelet picture: the TEXTURE of the sound.

The 26 band levels of the last 0.4 s, side by side, are a small picture: one column every
10 ms, 8 grey levels of 5 dB each. Rubber hums evenly, foam crackles in thin lines, sponge
comes in clouds. Haralick (1973) describes such a texture by asking: how often does grey
level a stand next to grey level b? This is counted for 4 kinds of neighbours (one step back
in time, one band up, both, four steps back), and every count gives 7 numbers:

    contrast, evenness, regularity, disorder, order along the line, average, spread

These 28 numbers are brought down to the 7 that change most between stretches of sound,
compared with how much they wobble anyway (slow feature analysis, Wiskott & Sejnowski 2002).
The directions are a fixed table, vact_tables.npz. It was made from 11 needle recordings
WITHOUT telling which tissue was where. A perfectly even sound, as only a computer makes it,
gives extreme numbers. So every number stays within what was heard in these recordings.

Nothing here looks ahead: neighbours are always earlier columns.
"""
import os

import numpy as np

TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vact_tables.npz")
LAST = 40                    # length of the picture (frames, 0.4 s)
SILENT = 0.02                # what a silent moment still counts
FLOOR, TOP = 10.0, 60.0      # the picture: dB above (quiet - FLOOR), at most TOP
GREYS, STEP = 8, 5.0         # grey levels, each so many dB
PAIRS = ((1, 0), (0, 1), (1, 1), (4, 0))        # neighbours: (frames back, bands up)


class TextureFeatures:
    """noise     how much every number wobbles from frame to frame (variance)
    between      how far apart different tissues are (variance)
    Both in units of the usual change of one tissue."""

    def __init__(self, bands=26):
        self._bands = bands
        tables = np.load(TABLES)
        self._to, self._mean = tables["directions"], tables["mean"]
        self.noise, self.between = tables["noise"], tables["between"]
        self._low, self._high = tables["low"], tables["high"]
        self.size = self.noise.size
        a, b = np.meshgrid(np.arange(GREYS), np.arange(GREYS), indexing="ij")
        self._a, self._b = a.ravel(), b.ravel()
        self._apart = (self._a - self._b) ** 2
        self.reset()

    def reset(self):
        size = len(PAIRS) * GREYS ** 2
        self._grey = np.zeros((5, self._bands), int)     # the newest columns, newest last
        self._rows = np.zeros((LAST, size))              # what each of the last frames gave
        self._weights = np.zeros(LAST)
        self._sum, self._weight = np.zeros(size), 0.0
        self._frame = 0
        self.described = np.zeros(len(PAIRS) * 7)

    def step(self, levels, weight, quiet):
        """One frame. levels: gated band levels (dB), None = nobody listened. weight: how
        much was heard. quiet: usual level of every band while it is quiet.
        Returns the 7 numbers of the last 0.4 s."""
        if levels is None or weight <= 0.0:
            now, weight = np.zeros(self._bands), 0.0
        else:
            now = np.clip(levels - quiet + FLOOR, 0.0, TOP)
        grey = np.minimum(now / STEP, GREYS - 1).astype(int)
        self._grey[:-1] = self._grey[1:]
        self._grey[-1] = grey
        if self._frame == 0:
            self._grey[:] = grey
        self._remember(max(weight, SILENT))
        self.described = self._describe(self._sum / self._weight)     # all 28
        x = (self.described - self._mean) @ self._to
        return np.clip(x, self._low, self._high)

    def _remember(self, weight):
        """Count the neighbours of the newest column, and forget the oldest."""
        g, bands = self._grey, self._bands
        row = np.concatenate([np.bincount(
            g[-1, :bands - up] * GREYS + g[-1 - back, up:], minlength=GREYS ** 2)
            / (bands - up) for back, up in PAIRS])
        i = self._frame % LAST
        self._sum += weight * row - self._rows[i]
        self._weight += weight - self._weights[i]
        self._rows[i], self._weights[i] = weight * row, weight
        self._frame += 1
        if i == 0:                                   # no slow build-up of rounding errors
            self._sum, self._weight = self._rows.sum(axis=0), self._weights.sum()

    def _describe(self, share):
        """share: how often each pair of grey levels was seen, for every kind of
        neighbour."""
        a, b, out = self._a, self._b, []
        for h in np.maximum(share, 0.0).reshape(len(PAIRS), -1):
            mean_a, mean_b = h @ a, h @ b
            spread_a = np.sqrt(max(h @ a ** 2 - mean_a ** 2, 0.0) + 1e-3)
            spread_b = np.sqrt(max(h @ b ** 2 - mean_b ** 2, 0.0) + 1e-3)
            out += [h @ self._apart, h @ (1.0 / (1.0 + self._apart)), h @ h,
                    -(h @ np.log(h + 1e-6)),
                    (h @ (a * b) - mean_a * mean_b) / (spread_a * spread_b),
                    mean_a, spread_a]
        return np.array(out)
