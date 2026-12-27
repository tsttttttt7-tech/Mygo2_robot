"""What all denoisers have in common, and the choice between them.

    "wavelet"   wavelet_denoise.py   wavelet bands, judged in blocks of time
    "gate"      spectral_gate.py     spectral gating
    "wiener"    wiener_filter.py     Wiener filter
    "off"

All of them work in the same way:

  1  The signal is cut into short pieces that overlap by three quarters.
  2  While the needle is in the air, they learn how loud the static is at every
     frequency. (The clustering tells when it is quiet, see denoise_worker.py.)
  3  Whatever is not louder than this static is turned down, in every piece.
  4  The pieces are added up again.

They differ only in step 3. To add a method of your own: write a class with
_look() and _clean() like the ones in wiener_filter.py, and add it to
make_denoiser() below and to METHODS.
"""
import numpy as np
from scipy.fft import irfft, rfft

from config import DENOISE_LEARN_SEC, SAMPLE_RATE

METHODS = ("wavelet", "gate", "wiener", "off")


class Denoiser:
    PARTS = 4               # overlapping pieces per window
    MIN_QUIET_SEC = 0.12    # so much quiet is needed before it starts to work
    KNOCK = 6.0             # louder than this x static: counts only this much
    AWAY_SEC = 0.15         # learn only from pieces this far away from a contact

    def __init__(self, rate, window_ms, down_db):
        self.rate = rate
        self.hop = int(round(rate * window_ms / 1000.0 / self.PARTS))
        self.window = self.hop * self.PARTS
        self.lag = self.window - self.hop          # output is this much behind
        t = (np.arange(self.window) + 0.5) / self.window
        self._shape = np.sin(np.pi * t).astype(np.float32)  # used twice: in, out
        self._floor = 10.0 ** (-down_db / 20.0)    # never turned down further
        self._keep = float(np.exp(-self.hop / rate / DENOISE_LEARN_SEC))
        self._enough = int(np.ceil(self.MIN_QUIET_SEC * rate / self.hop))
        self.forget()

    # --- what a method has to provide -------------------------------------------
    def _look(self, z):
        """z: the spectra of some pieces (pieces x frequencies). Returns (facts,
        work): facts = one row per piece, what there is to learn about static;
        work = whatever _clean() needs."""
        raise NotImplementedError

    def _clean(self, z, work):
        """Returns the spectra without static. self.static is the average of the
        facts while it was quiet."""
        raise NotImplementedError

    def _start(self):
        """Forget the last pieces (not the static)."""

    # --- the common part ------------------------------------------------------------
    def forget(self):
        """Learn the static again from nothing."""
        self.static = None
        self._heard = 0
        self.restart()

    def restart(self):
        """The next samples do not follow the last ones."""
        self._in = np.zeros(self.lag, dtype=np.float32)
        self._out = np.zeros(self.lag, dtype=np.float32)
        self._start()

    def process(self, new):
        """`hop` new samples in, or any multiple of it. Returns just as many
        finished samples, which lie `lag` samples further back, and the facts
        about every piece, for learn()."""
        n = new.size // self.hop
        x = np.concatenate([self._in, new], dtype=np.float32)
        self._in = x[n * self.hop:]
        pieces = np.lib.stride_tricks.sliding_window_view(x, self.window)
        z = rfft(pieces[::self.hop] * self._shape, axis=1)
        facts, work = self._look(z)
        if self._heard >= self._enough:
            z = self._clean(z, work)
        y = irfft(z, self.window, axis=1) * self._shape * (2.0 / self.PARTS)
        out = np.concatenate([self._out, np.zeros(n * self.hop, np.float32)])
        for i, piece in enumerate(y):
            out[i * self.hop:i * self.hop + self.window] += piece
        self._out = out[n * self.hop:]
        return out[:n * self.hop], facts

    def may_learn(self, is_quiet, middles):
        """Which of the pieces with these middles are only static? It must be quiet
        shortly before and after them, too: the first and the last moments of a
        contact are so soft that the clustering may miss them.
        is_quiet(sample numbers) -> bool array."""
        middles = np.asarray(middles)
        away = int(self.AWAY_SEC * self.rate)
        return is_quiet(middles - away) & is_quiet(middles) \
            & is_quiet(middles + away)

    def learn(self, facts):
        """Facts about pieces in which the needle was certainly in the air."""
        facts = facts[facts.any(axis=tuple(range(1, facts.ndim)))]
        if not len(facts):                         # digital silence: no static
            return
        self._heard += len(facts)
        if self.static is None:
            self.static = facts.mean(axis=0)
            return
        share = max(1.0 - self._keep ** len(facts),
                    len(facts) / self._heard)      # a plain average at first
        facts = np.minimum(facts, self.KNOCK * self.static + 1e-30)
        self.static = self.static + share * (facts.mean(axis=0) - self.static)


def make_denoiser(method, rate=SAMPLE_RATE):
    from spectral_gate import SpectralGate         # here, because these files
    from wavelet_denoise import WaveletDenoiser    # need this one first
    from wiener_filter import WienerFilter
    return {"wavelet": WaveletDenoiser, "gate": SpectralGate,
            "wiener": WienerFilter}[method](rate)


def denoise_recording(signal, quiet_at, method, rate=SAMPLE_RATE):
    """A whole recording at once, for Save. quiet_at(samples) -> bool array."""
    if method == "off":
        return signal
    denoiser = make_denoiser(method, rate)
    hop, lag = denoiser.hop, denoiser.lag
    n = -(-signal.size // hop) + lag // hop        # pieces
    x = np.zeros(n * hop, dtype=np.float32)
    x[:signal.size] = signal
    quiet = denoiser.may_learn(
        quiet_at, (np.arange(n) + 1) * hop - denoiser.window // 2)
    quiet &= (np.arange(n) + 1) * hop <= signal.size
    quiet[:lag // hop] = False                     # these are not complete
    some = 32                                      # pieces handled at once
    learned, first = 0, int(4.0 * rate / hop)      # learn 4 s of quiet before
    for a in range(0, n, some):
        if learned < first and quiet[a:a + some].any():
            facts = denoiser.process(x[a * hop:(a + some) * hop])[1]
            denoiser.learn(facts[quiet[a:a + some]])
            learned += int(quiet[a:a + some].sum())
    denoiser.restart()
    out = []
    for a in range(0, n, some):
        done, facts = denoiser.process(x[a * hop:(a + some) * hop])
        denoiser.learn(facts[quiet[a:a + some]])
        out.append(done)
    return np.concatenate(out)[lag:lag + signal.size]
