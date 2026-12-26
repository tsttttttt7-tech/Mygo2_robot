"""Runs any method over a trace exactly like the app does (tissue_methods.py), and learns the
yardstick for a set of features without labels."""
from bench import *
from layer_method import LayerMethod, HOLD
from border_finders import Cusum, BayesianBorders
from tissue_metric import TissueMetric
import math, numba as nb
LEAST, MATCH, MOST = 25, 10, 8

@nb.njit(cache=True)
def _best(sound, wobble, mean, var, k, centre, between, new, again, before, number, most, hold):
    best, at = -1e300, 1
    for i in range(k + (k < most)):
        s = 0.0
        if i < k:
            for d in range(sound.size):
                v = var[i, d] + wobble[d]; s -= .5 * (np.log(v) + (sound[d] - mean[i, d]) ** 2 / v)
            if before == i + 1: s -= again
        elif k:
            for d in range(sound.size):
                v = between[d] + wobble[d]; s -= .5 * (np.log(v) + (sound[d] - centre[d]) ** 2 / v)
            s += new
        if number == i + 1: s += hold
        if s > best: best, at = s, i + 1
    return at

class Layers(LayerMethod):
    """LayerMethod of the app, with its inner loop compiled, and the finder is told about borders."""
    def _which(self, end):
        a, b = self._start - self._first, end - self._first
        weight = self._weight[b] - self._weight[a]
        if weight <= 1e-9: return max(self._number, 1)
        return _best((self._sum[b] - self._sum[a]) / weight, 1.0 + self._noise / weight, self._mean, self._var,
                     self._known, self._centre, self._between, self._new, self._again, self._before, self._number,
                     self._most, HOLD)
    def _close(self, last, noticed):
        super()._close(last, noticed)
        f = getattr(self._finder, "border", None)
        if f: f(last)

class NoFinder:
    memory = None
    def start(self): pass
    def step(self, t, x, w): return None

def follow(tr, method, x, late=0, seen=None):
    """-> (labels at the end, labels when they appeared). x: numbers of every frame; `late`: they
    are ready so many frames later."""
    n = tr.n; live = np.zeros(n, int); visit, nxt = 0, 0; w, pop = tr.w, tr.pop
    def catch_up(end):
        nonlocal nxt
        for q in range(nxt, end):
            if w[q] > 0: method.step(q, x[min(q + late, n - 1)], w[q], pop[max(0, q - 3)])
            else: method.step(q)
        nxt = max(nxt, end)
    for t in range(n):
        now = tr.visit[t]
        if visit and now != visit:
            catch_up(tr.ended[t]); method.end(int(tr.ended[t]), t); visit = 0
        if now:
            if not visit:
                visit, nxt = now, max(tr.first[t], t + 1 - 1024 + late); method.begin(int(nxt))
            catch_up(t + 1 - late); method.show_until(t + 1)
        if t >= LATE and tr.contact_live[t - LATE]: live[t - LATE] = method.labels[t - LATE]
    end = np.where(tr.contact, method.labels[:n], 0).astype(int)
    live[n - LATE:] = end[n - LATE:]
    return end, live

# --- the yardstick --------------------------------------------------------------------------
_S = {k: getattr(cfg, k) for k in dir(cfg)}
_M = TissueMetric(_S, frame_noise())
VA_DIRECTIONS = _M.project.T / np.sqrt(_M.one_tissue)
VA_NOISE, VA_BETWEEN = _M.noise / _M.one_tissue, _M.between / _M.one_tissue

def learn_table(sets, dims=7, block=16):
    """Slow feature analysis on recordings WITHOUT labels (sets: [(numbers, weights, visits)]):
    which directions change most between stretches of 0.16 s of one recording, compared with the change
    from one stretch to the next? -> matrix, offset, noise, between, all in units of that change"""
    al, st, fr = [], [], []
    X = np.concatenate([f[(w > .05) & (v > 0)] for f, w, v in sets]); mu, sd = X.mean(0), X.std(0) + 1e-6
    u, s, vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
    k = int(min((s > .05 * s[0]).sum(), 20)); pca = (vt[:k].T / sd[:, None])
    for f, w, v in sets:
        b = []
        for q in np.unique(v[v > 0]):
            at = np.flatnonzero(v == q)
            for i in range(0, at.size - block + 1, block):
                j = at[i:i + block]; ww = w[j] * (w[j] > .05)
                if ww.sum() < 2: b.append(None); continue
                y = (f[j] - mu) @ pca; m = ww @ y / ww.sum(); b.append(m); fr.append(((y - m) * np.sqrt(ww / ww.sum())[:, None]).T @ ((y - m) * np.sqrt(ww / ww.sum())[:, None]))
            b.append(None)
        g = np.array([m for m in b if m is not None]); al.append(g - g.mean(0))
        st += [p - q for p, q in zip(b[1:], b[:-1]) if p is not None and q is not None]
    al, st = np.concatenate(al), np.array(st)
    A = al.T @ al / len(al); B = st.T @ st / len(st) / 2; B += .1 * np.trace(B) / k * np.eye(k)
    from scipy.linalg import eigh
    g, V = eigh(A, B); at = np.argsort(g)[::-1][:dims]; g, V = g[at], V[:, at]
    W = np.mean(fr, 0); noise = np.einsum("ji,jk,ki->i", V, W, V)
    return dict(to=pca @ V, mu=mu, noise=np.maximum(noise / .19, .5), between=np.maximum(2 * (g - 1), .3))

if __name__ == "__main__":          # does the harness reproduce the app?
    from features import rocket
    from picture_features import LATE as PL
    tt = [t for t in traces() if t.kind == "real"]
    tab = np.load(os.path.join(VA, "picture_tables.npz"))
    for name in ("rocket", "bayes"):
        r = []
        for t in tt:
            if name == "rocket":
                k = cfg.ROCKET_SCALE; x = rocket(t, None) * k; no, be = tab["rocket_noise"] * k * k, tab["rocket_between"] * k * k
                m = Layers(Cusum(no, 2., 40., 40), no, be, 1., 30, 20., 2.5, MOST, LEAST, MATCH); l = 8
            else:
                x = t.G @ VA_DIRECTIONS; l = 0
                m = Layers(BayesianBorders(VA_NOISE, VA_BETWEEN, .001, .06, 250), VA_NOISE, VA_BETWEEN, 1., 50, 20., 1., MOST, LEAST, MATCH)
            t0 = __import__("time").time(); e, li = follow(t, m, x, l); dt = __import__("time").time() - t0
            r.append(score(t, e, li))
        print(name, [round(float(a["end"]), 3) for a in r], {q: round(float(np.mean([a[q] for a in r])), 3) for q in r[0]}, "last run", round(dt, 2), "s")
