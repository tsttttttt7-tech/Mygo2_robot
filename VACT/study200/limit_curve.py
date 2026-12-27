"""Would more marked recordings help VACT 2? Taught with 1..7 of the new recordings, tested on one it never heard."""
from blind import *; import vact2, itertools
KS = start(os.path.join(CACHE2, "new.pkl")); tt = traces(); vact2.prepare_sounds(KS); K = vact2.K; r = np.random.RandomState(0); print("teach arguments:", K.teach.__code__.co_varnames[:K.teach.__code__.co_argcount])
base = np.mean([scores(tt[k], vact2.vact1(k)[1])[0] for k in KS]); print("untaught %.3f" % base)
def job(a):
    k, js = a; m = K.teach([vact2._s[j][0] for j in js], [vact2._s[j][1] for j in js], [tt[j].recs for j in js]); return scores(tt[k], K.follow(m.model, vact2._s[k][0])[1])[0]
from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp
with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as pool:
    for n in (2, 3, 5, 7):
        jobs = [(k, tuple(q)) for k in KS for q in ([c for c in itertools.combinations([j for j in KS if j != k], n)] if n == 7 else [tuple(r.permutation([j for j in KS if j != k])[:n]) for _ in range(4)])]; v = list(pool.map(job, jobs)); print(f"taught with {n} recordings: {np.mean(v):.3f}  (+- {np.std([np.mean([x for x, j in zip(v, jobs) if j[0] == k]) for k in KS]) / np.sqrt(8):.3f}, {len(v)} trials)", flush=True)
