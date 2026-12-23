"""held-out test of the REAL Engine in needle_live.py, fed in 5 ms blocks like the board. Seeds never used for tuning."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, sim80 as S, needle_live as L
from multiprocessing import Pool
def feed(E, codes):
    rest = np.median(codes[:400]); x = (codes.astype(float) - rest) / 2048
    for i in range(0, len(x), 400): E.feed(x[i:i + 400])
def taught(a):
    seed, diff, nm = a; w = S.World(seed); b = S.smooth(w.rng, 6); M = [w.material(diff, b) for _ in range(nm + 1)]; lev = 10 ** (w.rng.uniform(-38, -24) / 20)
    E = L.Engine(S.FS)
    for i in range(nm):                                                # user presses the key, scratches 9 s (with lifts), it stops by itself
        c, _, _ = S.render(w, [(i, M[i], 9)], seed * 10 + i, quiet=1.5 if i == 0 else .5, level=lev)
        if i: E.start_teach(i); feed(E, c)
        else: feed(E, c[:int(1.3 * S.FS)]); E.start_teach(0); feed(E, c[int(1.3 * S.FS):])
        if E.teaching is not None: E.end_teach()
    seq = []; last = -1
    for _ in range(8):
        i = int(w.rng.integers(nm))
        while i == last: i = int(w.rng.integers(nm))
        seq.append((i, M[i], w.rng.uniform(2, 4))); last = i
    seq.append((nm, M[nm], 3.)); c, tr, con = S.render(w, seq, seed * 10 + 9, quiet=.5, level=lev)
    n0 = E.n; feed(E, c); o = np.array(E.states[n0:]); T = np.arange(len(o)) * .01 - .006
    truth = np.array([[i for t, i in tr if t <= tt][-1] if tt >= tr[0][0] else -9 for tt in T]); lat = []; false = 0
    for k, (t, i) in enumerate(tr[:-1]):
        z = np.where((T >= t) & (T < tr[k + 1][0]) & (o != L.NONE))[0]
        if len(z):
            ok = np.where(o[z] == i)[0]; lat.append(ok[0] * .01 if len(ok) else 9.)
            if len(ok): false += int((np.diff(o[z[ok[0]:]]) != 0).sum())
    late = (o != L.NONE) & (truth >= 0) & (truth < nm)
    for t, _ in tr: late &= ~((T >= t) & (T < t + .4))
    u = (o != L.NONE) & (truth == nm) & (T > tr[-1][0] + .5)
    return [np.mean(o[late] == truth[late]), np.median(lat), np.mean(np.array(lat) > .5), false / 8, np.mean(o[u] == L.OTHER), np.min(list(E.taught.pairs.values()))]
def auto(a):
    seed, diff, nm = a; w = S.World(seed); b = S.smooth(w.rng, 6); M = [w.material(diff, b) for _ in range(nm)]; order = list(range(nm)) + ([0] if nm > 1 else [])
    c, tr, con = S.render(w, [(i, M[i], w.rng.uniform(4, 7) * (3 if nm == 1 else 1)) for i in order], seed * 7, level=10 ** (w.rng.uniform(-38, -24) / 20))
    E = L.Engine(S.FS); feed(E, c); o = E.final_states(); T = np.arange(len(o)) * .01; truth = np.array([[i for t, i in tr if t <= tt][-1] if tt >= tr[0][0] else -9 for tt in T])
    late = (o != L.NONE) & (truth >= 0)
    for t, _ in tr: late &= ~((T >= t) & (T < t + .7))
    q, t = o[late], truth[late]; used = {}
    for v in sorted(set(q), key=lambda v: -(q == v).sum()):
        z = np.bincount(t[q == v]).argmax()
        if z not in used.values(): used[v] = z
    return [np.mean([used.get(v, -5) == z for v, z in zip(q, t)]), sum((q == v).mean() > .03 for v in set(q)) - nm, (np.diff(q) != 0).sum() - (len(tr) - 1)]
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    with Pool(4) as p:
        for d in (6., 4., 2.5):
            r = np.array(p.map(taught, [(s, d, 2 + s % 3) for s in range(5000, 5000 + n)])); print(f"TAUGHT, materials differ by {d} dB: correct {r[:,0].mean():.3f} (worst 10% {np.quantile(r[:,0],.1):.2f}) | decides in {1000*np.median(r[:,1]):.0f} ms, slower than 0.5 s {r[:,2].mean():.2f} | false changes per segment {r[:,3].mean():.2f} | untaught material -> UNKNOWN {r[:,4].mean():.2f}", flush=True)
        for d, nm in ((6., 1), (8., 0), (6., 0), (4., 0)):
            r = np.array(p.map(auto, [(s, d, nm or 2 + s % 2) for s in range(6000, 6000 + n)])); print(f"AUTO, {'ONE material' if nm else f'2-3 materials, {d} dB'}: correct {r[:,0].mean():.2f} | right number of tissues {np.mean(r[:,1]==0):.2f} | extra changes {r[:,2].mean():.1f}", flush=True)
