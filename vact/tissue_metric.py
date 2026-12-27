"""Step 4 of tissue clustering: when are two sounds DIFFERENT tissues?

Two sounds are different tissues if they differ by more than one tissue varies by
itself. What varies anyway: random wobble between frames, the needle's resonance
sliding up while it goes deeper, pushing harder or softer, and slow vibration in
the lowest bands. `TissueMetric` finds the few directions in the 26 band levels in
which two tissues are expected to differ clearly MORE than that. Everything here
is general knowledge written as plain numbers (config.py, section 5f); nothing is
learned from recordings.
"""
import numpy as np
from scipy.linalg import eigh

from tissue_features import band_edges


class TissueMetric:
    """project   the directions that count (directions x bands)
    between      expected spread of different tissues along them (variance)
    noise        random wobble of one single frame along them (variance)
    one_tissue   how far one tissue moves from insertion to insertion (variance);
                 set by `allow()`"""

    def __init__(self, settings, frame_noise):
        s, n = settings, frame_noise.shape[0]
        self._range = s["TISSUE_RANGE_DB"]
        octave = np.log2(band_edges()[1:-1])
        gap = octave[:, None] - octave[None, :]

        def smooth(width):            # neighbouring bands change together
            return np.exp(-0.5 * (gap / width) ** 2)

        loud = np.ones((n, n))                    # all bands up or down together
        shape = np.eye(n) - loud / n              # what is left without loudness
        # A) expected differences between two tissues
        tissue = (s["TISSUE_LOUDNESS_WEIGHT"] * loud
                  + shape @ smooth(s["TISSUE_BAND_WIDTH_OCT"]) @ shape)
        # B) wobble from frame to frame - averages out within a few frames
        wobble = (frame_noise + s["TISSUE_WOBBLE_LOUDNESS_DB"] ** 2 * loud
                  + s["TISSUE_WOBBLE_SHAPE_DB"] ** 2
                  * smooth(s["TISSUE_BAND_WIDTH_OCT"]))
        # C) nuisance that does NOT average out: the needle's resonance sliding
        #    with depth, pushing harder or softer, the lowest bands, which a
        #    vibrating table or a trembling hand fills, and a little in every
        #    single band
        self._rumble = s["TISSUE_RUMBLE_DB"] * np.exp(
            -(octave - octave[0]) / s["TISSUE_RUMBLE_WIDTH_OCT"])
        nuisance = (s["TISSUE_RIDGE_DB"] ** 2
                    * shape @ smooth(s["TISSUE_RIDGE_WIDTH_OCT"]) @ shape
                    + s["TISSUE_PUSH_DB"] ** 2 * loud
                    + np.outer(self._rumble, self._rumble)
                    + s["TISSUE_BAND_DB"] ** 2 * np.eye(n))

        gain, v = eigh(tissue, wobble / 3.0 + nuisance + 1e-3 * np.eye(n))
        best = np.argsort(gain)[::-1][:int(s["TISSUE_DIMS"])]
        v, self._gain = v[:, best], np.maximum(gain[best], 1e-9)
        self.project = v.T
        self._nuisance = np.einsum("ji,jk,ki->i", v, nuisance, v)
        self.between = self._gain * s["TISSUE_DIFFERENCE"] ** 2
        self.noise = np.einsum("ji,jk,ki->i", v, wobble, v) / s["TISSUE_EVIDENCE"]
        self.allow(s["TISSUE_VARIATION"])

    def allow(self, variation):
        """variation: how much one tissue may change between insertions (dB)."""
        self.one_tissue = self._gain * variation ** 2 + self._nuisance

    def place(self, levels):
        """Average band levels (one row or many) -> where they lie along the
        directions that count. Bands far below the loudest one carry background,
        not tissue: they all count as equally silent. The loudest one must not be
        rumble, because that would hide a faint crackle; so the low bands need a
        head start."""
        loudest = (levels - 2.0 * self._rumble).max(axis=-1, keepdims=True)
        floor = loudest - self._range
        levels = levels + 10.0 * np.log10(1.0 + 10.0 ** ((floor - levels) / 10.0))
        return levels @ self.project.T

    def fit(self, levels, weight, mean, var):
        """How well does an average sound fit to a tissue (or to several) that lies
        at `mean`, known up to `var`? A log-likelihood: higher = better."""
        x = self.place(levels)
        v = var + self.one_tissue + self.noise / weight
        return -0.5 * (np.log(v) + (x - mean) ** 2 / v).sum(-1)

    def change(self, sum1, n1, sum2, n2, inside, uneven=1.0):
        """How sure is it that two stretches of sound are two tissues, not one?
        sum: summed-up levels along the directions, n: weight; one row per case.
        inside: how much the sound may change inside one tissue. uneven: how much it
        really does in this session, compared with that (one number per case).
        > 0 = two."""
        n1, n2 = np.maximum(n1, 1e-9)[:, None], np.maximum(n2, 1e-9)[:, None]
        step = sum1 / n1 - sum2 / n2
        same = self.noise * (1.0 / n1 + 1.0 / n2) + self.one_tissue * inside
        same = same * np.reshape(uneven, (-1, 1))
        other = same + 2.0 * self.between
        return 0.5 * (step ** 2 * (1.0 / same - 1.0 / other)
                      - np.log(other / same)).sum(1)
