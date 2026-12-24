"""MORSE WAVELET MATH (inlined from morseutils.py; ** -> * bug fixed).

This is the signal-processing core: it builds Morse wavelets and uses them to
turn a 1-D audio signal into a scalogram (a time/frequency energy image,
similar in spirit to a spectrogram but built from wavelets instead of FFT
windows).

Two ways to run the transform are provided:

- `MorseCWT`          - the reference: transforms a complete recording.
- `StreamingMorseCWT` - the live path (and Save): the same numbers, one picture
  column at a time as the sound arrives.

You should not need to edit this file to change how the app behaves - the
knobs that matter (gamma, beta, voices per octave, frequency limits, column
width) all live in config.py and are passed in from there.
"""
import numpy as np
from scipy.fft import fft as _fft, ifft as _ifft
from scipy.special import gammaln, eval_genlaguerre

from config import SAMPLE_RATE, WAVELET_GAMMA, WAVELET_BETA, WAVELET_VPO, \
    WAVELET_FREQ_LIMITS, WAVELET_COL_MS, WAVELET_SUB, WAVELET_SUPPORT


def _check_gamma_beta(gamma, beta):
    if gamma < 0:
        raise ValueError("Gamma must be positive")
    if beta < 0:
        raise ValueError("Beta must be positive")


def morsefreq(gamma, beta):
    _check_gamma_beta(gamma, beta)
    return np.exp((np.log(beta) - np.log(gamma)) / gamma)


def morseafunc(gamma, beta, *, normalization="bandpass", order=1):
    _check_gamma_beta(gamma, beta)
    if normalization == "bandpass":
        w_p = morsefreq(gamma, beta)
        return 2.0 if beta == 0 else 2.0 / np.exp(beta * np.log(w_p) - w_p ** gamma)
    if normalization == "energy":
        r = (2 * beta + 1) / gamma
        return np.sqrt(2 * np.pi * gamma * (2 ** r)
                       * np.exp(gammaln(order) - gammaln(order + r - 1)))
    raise ValueError("normalization must be 'bandpass' or 'energy'")


def _laguerre(x, k, c):
    x = np.atleast_1d(np.array(x).squeeze())
    return eval_genlaguerre(k, c, x).astype(np.float64)


def _morsewave_first_family(fact, N, n_wavelets, gamma, beta, w, psizero,
                            *, normalization="bandpass"):
    w = np.atleast_1d(np.array(w).squeeze())
    psizero = np.atleast_1d(np.array(psizero).squeeze())
    r = (2 * beta + 1) / gamma
    c = r - 1
    L = 0 * w
    index = np.arange(round(N / 2)).astype(int)
    psif = np.zeros((len(psizero), 1, n_wavelets))
    for nn in range(n_wavelets):
        if normalization == "energy":
            A = morseafunc(gamma, beta, order=nn + 1, normalization="energy")
            coeff = np.sqrt(1 / fact) * A
        else:
            if beta != 0:
                coeff = np.sqrt(np.exp(gammaln(r) + gammaln(nn + 1) - gammaln(nn + r)))
            else:
                coeff = 1
        L[index] = _laguerre(2 * w[index] ** gamma, nn, c)
        psif[:, 0, nn] = coeff * psizero * L
    return psif


def _morsewave(N, n_wavelets, gamma, beta, freq, *, normalization="bandpass"):
    f0 = morsefreq(gamma, beta)
    fact = freq / f0
    w = 2 * np.pi * np.linspace(0, 1 - 1 / N, N) / fact
    with np.errstate(divide="ignore", invalid="ignore"):
        if normalization == "energy":
            if beta == 0:
                psizero = np.exp(-w ** gamma)
            else:
                # FIXED: original had `beta ** np.log(w)` (a ** vs * typo)
                psizero = np.exp(beta * np.log(w) - w ** gamma)
        else:  # bandpass
            if beta == 0:
                psizero = 2 * np.exp(-w ** gamma)
            else:
                psizero = 2 * np.exp(-beta * np.log(f0) + f0 ** gamma
                                     + beta * np.log(w) - w ** gamma)
    psizero[0] /= 2
    psizero = np.where(np.isnan(psizero), 0.0, psizero)
    X = _morsewave_first_family(fact, N, n_wavelets, gamma, beta, w, psizero,
                                normalization=normalization)
    X = np.where(np.isinf(X), 0.0, X)
    X = np.where(np.isnan(X), 0.0, X)
    wmat = np.broadcast_to(w[:, None, None], (len(w), 1, n_wavelets))
    Xr = X * np.exp(1j * wmat * (N + 1) / 2 * fact)
    x = np.fft.ifft(Xr, axis=0)
    return x, X


def morsewave(N, gamma, beta, freq, *, normalization="bandpass"):
    _check_gamma_beta(gamma, beta)
    psi, psif = _morsewave(N, 1, gamma, beta, abs(freq), normalization=normalization)
    return psi.squeeze(), psif.squeeze()


def morsehigh(gamma, beta, eta=0.1):
    _check_gamma_beta(gamma, beta)
    Ngrid = 10000
    w_high = np.linspace(1e-12, np.pi, Ngrid)
    w = morsefreq(gamma, beta) * np.pi / w_high
    lnpsi1 = (beta / gamma) * np.log(np.exp(1) * gamma / beta)
    lnpsi2 = beta * np.log(w) - w ** gamma
    lnpsi = lnpsi1 + lnpsi2
    idx = np.argwhere(np.log(eta) - lnpsi < 0).squeeze()[0]
    return w_high[idx]


class MorseCWT:
    """Self-contained Morse-wavelet CWT (scipy overlap-add convolution)."""

    def __init__(self, gamma=WAVELET_GAMMA, beta=WAVELET_BETA, fs=SAMPLE_RATE):
        self.gamma = gamma
        self.beta = beta
        self.fs = float(fs)

    def _hz_to_nr(self, hz):
        return np.array(hz) / (self.fs / 2.0) * np.pi

    def _nr_to_hz(self, nr):
        return np.array(nr) / np.pi * self.fs / 2.0

    def _compute_lengths(self, nr):
        w0 = morsefreq(self.gamma, self.beta)
        base = (2 * np.sqrt(2) * np.sqrt(self.gamma * self.beta) / w0 * 4)
        return np.ceil((w0 / nr) * base).astype(int)

    def _freq_bounds(self, N, p=1):
        wh = morsehigh(self.gamma, self.beta)
        w0 = morsefreq(self.gamma, self.beta)
        base = (2 * np.sqrt(2) * np.sqrt(self.gamma * self.beta)) / w0
        max_scale = int(np.floor(N / p)) / base
        wl = w0 / max_scale
        return self._nr_to_hz([wl, wh])

    def transform(self, data, *, voices_per_octave=WAVELET_VPO,
                  freq_limits=WAVELET_FREQ_LIMITS):
        data = np.asarray(data, dtype=np.float64).squeeze()
        data = data - np.mean(data)
        N = data.shape[-1]

        f_low, f_high = self._freq_bounds(N)
        if freq_limits is not None:
            lo, hi = sorted(freq_limits)
            f_low = max(f_low, lo)
            f_high = min(f_high, hi)

        n_octaves = np.log2(f_high / f_low)
        J = np.floor(n_octaves * voices_per_octave)
        j = np.arange(J + 1)
        freqs = f_high / 2 ** (j / voices_per_octave)   # descending

        nr = self._hz_to_nr(freqs)
        lengths = self._compute_lengths(nr)

        out = np.zeros((len(freqs), N))
        for i, (nf, L) in enumerate(zip(nr, lengths)):
            kernel, _ = morsewave(int(L), self.gamma, self.beta, nf,
                                  normalization="bandpass")
            kernel = kernel.conj()
            M = len(kernel)
            fl = 65536
            while fl < 10 * M:
                fl *= 4
            res = np.zeros(N + M - 1, dtype=complex)
            cs = min(fl - M + 1, N)
            kfd = _fft(kernel, n=fl)
            for st in range(0, N, cs):
                length = min(cs, N - st)
                cfd = _fft(data[st:st + length], n=fl) * kfd
                cc = _ifft(cfd)[:length + M - 1]
                res[st:st + len(cc)] += cc
            start = (len(res) - N) // 2
            out[i] = np.abs(res[start:start + N])
        return freqs, out


class StreamingMorseCWT:
    """The same transform as MorseCWT, computed column by column while the
    sound arrives.

    Every wavelet is laid out once as a column of a matrix, so one picture
    column is a matrix product. High frequencies have short wavelets, so there
    is one matrix per octave, only as long as needed. Compared with
    re-transforming a short window over and over, this has no window edges to
    smear the picture, and each column is computed exactly once.
    tests/test_wavelet.py checks that the numbers equal MorseCWT.

    A column at sample `n` needs `lookahead` samples after `n`: a wavelet looks
    both ways, and low notes need the longest look. To shorten that wait (51 ms
    instead of 85 ms), the longest wavelets lose their faint outer ends: no
    wavelet may reach further than WAVELET_SUPPORT x the longest one. Only the
    lowest octave is affected, by less than 1 dB. The wait is part of
    VIEW_DELAY_MS in config.py.
    """

    def __init__(self, gamma=WAVELET_GAMMA, beta=WAVELET_BETA, fs=SAMPLE_RATE,
                 voices_per_octave=WAVELET_VPO, freq_limits=WAVELET_FREQ_LIMITS,
                 col_samples=None, sub=WAVELET_SUB,
                 support=WAVELET_SUPPORT):
        self.fs = float(fs)
        self.hop = int(col_samples or round(fs * WAVELET_COL_MS / 1000.0))
        self._sub = max(1, int(sub))
        ref = MorseCWT(gamma, beta, fs)
        lo, hi = sorted(freq_limits)
        hi = min(hi, float(ref._nr_to_hz(morsehigh(gamma, beta))))
        j = np.arange(np.floor(np.log2(hi / lo) * voices_per_octave) + 1)
        self.frequencies = hi / 2 ** (j / voices_per_octave)       # descending
        nr = ref._hz_to_nr(self.frequencies)
        lengths = ref._compute_lengths(nr)
        reach = int(np.ceil(support * int(lengths.max()) / 2.0))
        self.lookahead = reach                       # samples needed after n
        self.lookback = reach                        # samples needed before n
        # one group per octave: (its rows, samples to each side, real, imaginary)
        self._groups = []
        octave = np.floor(np.log2(lengths.max() / lengths) + 1e-9).astype(int)
        for k in np.unique(octave):
            rows = np.flatnonzero(octave == k)
            half = min(reach, int(np.ceil(lengths[rows].max() / 2.0)))
            bank = np.zeros((2 * half + 1, rows.size), dtype=np.complex128)
            for i, row in enumerate(rows):
                m = int(lengths[row])
                kernel, _ = morsewave(m, gamma, beta, nr[row])
                # convolution: output(n) = sum_k kernel[k] * x[n + middle - k]
                offset = (m - 1) // 2 - np.arange(m)
                use = np.abs(offset) <= half
                bank[half + offset[use], i] = np.conj(kernel)[use]
            self._groups.append((slice(rows[0], rows[-1] + 1), half,
                                 np.ascontiguousarray(bank.real, np.float32),
                                 np.ascontiguousarray(bank.imag, np.float32)))

    def power_at(self, segment, n_points, step):
        """Wavelet power at n_points samples spaced `step` apart. `segment`
        starts `lookback` samples before the first point and ends `lookahead`
        samples after the last. Returns (n_points, n_freq)."""
        x = np.asarray(segment, dtype=np.float32)
        out = np.empty((n_points, len(self.frequencies)), dtype=np.float32)
        for rows, half, re, im in self._groups:
            pieces = np.empty((n_points, 2 * half + 1), dtype=np.float32)
            for i in range(n_points):
                a = self.lookback - half + i * step
                pieces[i] = x[a:a + 2 * half + 1]
            out[:, rows] = (pieces @ re) ** 2 + (pieces @ im) ** 2
        return out

    def columns(self, read, first, last):
        """Picture columns first..last-1 as (n_columns, n_freq) power.

        Column c covers samples c*hop .. (c+1)*hop-1. Its value is the mean
        power of a few points inside that span, so short pops between columns
        are not missed. `read(a, b)` must return samples a..b-1.
        """
        step = max(1, self.hop // self._sub)
        out = np.empty((last - first, len(self.frequencies)), dtype=np.float32)
        for c in range(first, last):
            p0 = c * self.hop + step // 2
            seg = read(p0 - self.lookback,
                       p0 + (self._sub - 1) * step + self.lookahead + 1)
            out[c - first] = self.power_at(seg, self._sub, step).mean(axis=0)
        return out

    def last_ready_column(self, count):
        """Number of columns that can be computed once `count` samples are in."""
        step = max(1, self.hop // self._sub)
        need = step // 2 + (self._sub - 1) * step + self.lookahead + 1
        return max(0, (int(count) - need) // self.hop + 1)
