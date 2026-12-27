"""Nine more descriptions of the sound, each causal: a row uses only what was heard up to the end of its frame."""
from core import *
from features import moving, picture, framed, _db, _spec, _frac, PIC
from scipy.signal import butter, sosfilt, lfilter
def hjorth(tr, x):
    """Hjorth 1970 (brain waves): activity, mobility, complexity; plus zero crossings and crest factor, over 0.1 s"""
    x = sosfilt(butter(2, 60, "hp", fs=RATE, output="sos"), x); a = np.diff(x, prepend=0.); b = np.diff(a, prepend=0.); W_ = 4000; e = lambda y: framed(y * y, tr.n, HOP, W_) + 1e-12; v, d, c = e(x), e(a), e(b); mob = np.sqrt(d / v)
    z = framed((np.r_[0., x[1:] * x[:-1]] < 0).astype(float), tr.n, HOP, W_); top = np.abs(x[:tr.n * HOP]).reshape(tr.n, HOP).max(1); top = np.max([np.r_[np.zeros(k), top[:tr.n - k]] for k in range(10)], 0)
    return np.c_[_db(v), 20 * np.log(mob), 20 * np.log(np.sqrt(c / d) / mob), 20 * np.log(z + 1e-3), 20 * np.log(top / np.sqrt(v) + 1)]
def shape(tr, x):
    """spectral shape: center, width, skewness, peakedness, roll-off, flatness, slope of the gated bands"""
    P = picture(tr); W_ = np.expm1(P / 10 * np.log(10) / 2) + 1e-6; W_ = W_ / W_.sum(1, keepdims=True); f = np.arange(26.); c = W_ @ f; g = f[None] - c[:, None]; s = np.sqrt((W_ * g * g).sum(1)) + .1
    c2 = np.cumsum(W_, 1); roll = (c2 < .85).sum(1); fl = np.log(W_ + 1e-6).mean(1) - np.log(W_.mean(1)); t = f - f.mean(); return np.c_[c, s, 3 * (W_ * g ** 3).sum(1) / s ** 3, (W_ * g ** 4).sum(1) / s ** 4, roll, 3 * fl, P @ t / (t @ t) * 5, P.mean(1)]
def area(tr, x):
    """linear prediction as a row of tubes (log area ratios), from the speech technique"""
    P = _spec(tr, sosfilt(butter(2, [80, 12000], "bp", fs=RATE, output="sos"), x), 1280)[:, :400]; R = np.fft.irfft(P, axis=1)[:, :13]; R = moving(R, 5); out = np.zeros((tr.n, 13))
    for t, r in enumerate(R):
        e = r[0] * 1.001 + 1e-10; a = np.zeros(13); a[0] = 1
        for i in range(1, 13): k = -np.clip((r[i] + a[1:i] @ r[i - 1:0:-1]) / e, -.999, .999); a[1:i + 1] = np.r_[a[1:i] + k * a[1:i][::-1], k]; e *= 1 - k * k; out[t, i - 1] = 5 * np.log((1 + k) / (1 - k))
        out[t, 12] = _db(e, 1e-10)
    return out
def modulation(tr, x):
    """modulation spectrum: how fast do low, middle and high sounds come and go? (Fourier transform of 0.64 s of their envelopes)"""
    P = picture(tr); B = np.stack([P[:, :7].mean(1), P[:, 7:13].mean(1), P[:, 13:19].mean(1), P[:, 19:].mean(1)], 1); B = np.r_[np.repeat(B[:1], 63, 0), B]; V = np.lib.stride_tricks.sliding_window_view(B, 64, 0); F = np.abs(np.fft.rfft((V - V.mean(2, keepdims=True)) * np.hanning(64), axis=2)); g = [(1, 3), (3, 6), (6, 12), (12, 32)]
    return np.concatenate([5 * np.log(F[:, :, a:b].mean(2) + 3) for a, b in g] + [V.mean(2)], 1)
def rasta(tr, x):
    """RASTA (Hermansky 1994): only changes at the speed of speech pass; steady coloring is removed"""
    P = picture(tr); return moving(np.abs(lfilter(.1 * np.array([2., 1., 0., -1., -2.]), [1., -.94], P, axis=0)), 10)
def codebook(tr, x):
    """bag of sounds: which of 24 fixed typical sounds were heard how often in the last 0.4 s? (codebook from the recordings without marks)"""
    C = np.load(os.path.join(CACHE2, "codebook.npy")); P = picture(tr); D = ((P[:, None] - C[None]) ** 2).sum(2); H = np.exp(-(D - D.min(1, keepdims=True)) / 200); H /= H.sum(1, keepdims=True); return 10 * np.sqrt(moving(H, PIC, tr.w))
def nmf(tr, x):
    """non-negative matrix factorization: the sound as a sum of 10 fixed parts, how strong is each? (parts from the recordings without marks)"""
    D = np.load(os.path.join(CACHE2, "parts.npy")); P = picture(tr) + 1e-3; A = np.ones((tr.n, len(D)))
    for _ in range(40): A *= (P @ D.T) / (A @ D @ D.T + 1e-6)
    return moving(np.sqrt(A) * 3, 10)
def variogram(tr, x):
    """variogram (geostatistics): how much does the picture differ from itself 1, 2, 4, 8, 16 frames and 1, 2, 4 bands away?"""
    P = picture(tr); out = []
    for k in (1, 2, 4, 8, 16): d = np.zeros((tr.n, 1)); d[k:, 0] = ((P[k:] - P[:-k]) ** 2).mean(1); out.append(5 * np.log(moving(d, PIC) + 1))
    for k in (1, 2, 4): out.append(5 * np.log(moving(((P[:, k:] - P[:, :-k]) ** 2).mean(1)[:, None], PIC) + 1))
    return np.hstack(out + [moving(P.mean(1)[:, None], PIC)])
def crest(tr, x):
    """crest factor and entropy per band: hits or steady noise?"""
    out = []
    for lo in np.geomspace(120, 7000, 7):
        e = framed(sosfilt(butter(2, [lo, lo * 1.75], "bp", fs=RATE, output="sos"), x) ** 2, tr.n * 5, 80, 80).reshape(tr.n, 5) + 1e-10; e = np.hstack([np.r_[np.repeat(e[:1], k, 0), e[:tr.n - k]] for k in range(10)]); q = e / e.sum(1, keepdims=True); out += [_db(e.max(1) / e.mean(1), 0), -8 * (q * np.log(q)).sum(1) / np.log(50)]
    return np.array(out).T
NEW = dict(hjorth=hjorth, shape=shape, area=area, modulation=modulation, rasta=rasta, codebook=codebook, nmf=nmf, variogram=variogram, crest=crest)
def compute(job):
    tr, x = job; x = np.r_[x.astype(float), np.zeros(max(0, tr.n * HOP - x.size))]; return {n: np.nan_to_num(np.asarray(f(tr, x), float)).astype(np.float32) for n, f in NEW.items()}
if __name__ == "__main__":
    import sounds; from concurrent.futures import ProcessPoolExecutor; from drive import learn_table; tt = traces(); ss = pickle.load(open(os.path.join(CACHE, "sessions.pkl"), "rb")); free = [k for k, t in enumerate(tt) if t.kind == "order"]
    Z = np.concatenate([picture(tt[k])[(tt[k].w > .05) & (tt[k].visit > 0)] for k in free]); from sklearn.cluster import KMeans; from sklearn.decomposition import NMF
    np.save(os.path.join(CACHE2, "codebook.npy"), KMeans(24, random_state=0, n_init=3).fit(Z).cluster_centers_); np.save(os.path.join(CACHE2, "parts.npy"), (lambda H: H / np.linalg.norm(H, axis=1, keepdims=True))(NMF(10, random_state=0, max_iter=400, init="nndsvda").fit(Z).components_))
    with ProcessPoolExecutor(4) as pool: F = list(pool.map(sounds.compute, [(t, s_.piece.signal) for t, s_ in zip(tt, ss)]))
    T = {n: learn_table([(F[k][n].astype(float), tt[k].w, tt[k].visit) for k in free]) for n in NEW}; pickle.dump((F, T), open(os.path.join(CACHE2, "sounds.pkl"), "wb"))
    for n in NEW: print(n, F[0][n].shape, "noise", T[n]["noise"].round(1), "between", T[n]["between"].round(1))
