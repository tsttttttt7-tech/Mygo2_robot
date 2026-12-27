"""random settings for the one model; every result is kept (setting x session)"""
from vote_try import *; import beam, time
SOUND = ["va", "haralick", "hog", "bands", "hjorth", "teager", "lbp", "cepstrum", "packet", "scattering", "emission", "tamura", "gabor", "shape", "variogram", "higuchi", "contrast", "modulation", "nmf", "plp", "crest", "rqa", "codebook"]
def setting(seed):
    r = np.random.RandomState(seed); q = {}
    for a, (d_, lo, hi) in beam.SPACE.items(): q[a] = float(lo + r.rand() * (hi - lo)) if a in ("again", "shortest") else float(lo * (hi / lo) ** r.rand())
    q["popgain"] = 0. if r.rand() < .1 else q["popgain"]; q["sounds"] = sorted(r.choice(SOUND, r.choice([1, 2, 3], p=[.4, .4, .2]), replace=False).tolist()); return q
def hear(names, k): return np.hstack([M.X[n][k][:tt[k].n] for n in names]), np.concatenate([M.T[n]["noise"] for n in names]), np.concatenate([M.T[n]["between"] for n in names])
def live(q, k): return beam.run(tt[k], *hear(q["sounds"], k), q)
def one_(seed):
    q = setting(seed) if isinstance(seed, int) else seed; return seed, q, np.array([quick(*Y[i], live(q, k)) for i, k in enumerate(KS_)], np.float32)
def nested(S, kind, top=1):
    """held-out score of "take the setting that is best on the other recordings" """
    s = np.zeros(len(KS_)); pick = {}
    for r in set(recs):
        ok = np.array([not set(x) & set(r) for x in recs]); use = (0, 1) if kind == "old" else (0, 1, 2); v = mean3(S, ok & np.isin(group, use), use); b = np.argsort(-v)[:top]; pick[r] = b
        for i, x in enumerate(recs):
            if x == r: s[i] = S[b, i].mean()
    a = [s[group == g].mean() for g in range(3)]; return (a[0] + a[1]) / 2, a[2], s, pick
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp; a, b = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); live(setting(0), KS_[0])
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: R1 = list(pool.map(one_, range(a, b), chunksize=4))
    pickle.dump(R1, open(os.path.join(CACHE2, f"beam_{a}_{b}.pkl"), "wb")); print(len(R1), "settings", round(time.time() - t0), "s")
