"""Study of 200 online methods. Foundation: sessions, scores, tries.

RULES (written down before the new recordings were opened)
 1 Online: a method gets one frame (10 ms) after the other, keeps a bounded memory, never sees the future.
 2 What is judged: the label shown LIVE, 120 ms after the sound.
 3 Main score "every layer counts the same": numbers are matched one to one with the materials, then the share of
   right time is computed per material and averaged. Silence shown as a number = wrong. One constant number gets 1/K.
 4 All get the same contact (from VA's force and sound detector). Nobody gets VA's pop detector, except methods
   that are called hybrids and say so.
 5 Every method has the same number of tries for its settings. Settings for a session are chosen on sessions
   that contain none of its recordings.
 6 Taught methods (classifiers) learn from marked recordings that are not in the session. The others get no labels.
 7 New recordings: opened only after everything is frozen. Settings: chosen on the old ones. Taught methods learn there
   from the OTHER new recordings (leave one out), because the materials are new.
"""
import os, sys, pickle
_me = os.path.dirname(os.path.abspath(__file__)); sys.path[1:1] = [p for p in (os.path.join(_me, "..", "cmp"), os.path.join(_me, "..", "comparison")) if os.path.isdir(p)]
from bench import *
import bench
HOME = os.path.dirname(os.path.abspath(sys.modules[__name__].__file__)); CACHE2 = os.path.join(HOME, "cache"); EDGE = cfg.LABEL_EDGE_MS / 1000.
TRIES = 24
def truth(tr):
    """0 = does not count, 1.. = material"""
    names = sorted({p[0] for p in tr.parts}); y = np.zeros(tr.n, int); t = tr.heard.times[:tr.n]
    for m, a, b in tr.parts: y[(t >= a + EDGE) & (t < b - EDGE)] = 1 + names.index(m)
    return y, names
def scores(tr, lab):
    """-> (every layer counts the same, share of time). Written independently of the app's label_score.py"""
    from scipy.optimize import linear_sum_assignment
    y, names = truth(tr); K = len(names); lab = np.asarray(lab, int)[:tr.n]; T = np.zeros((K, max(int(lab.max(initial=0)), K) + 1))
    for m in range(K): T[m] = np.bincount(np.maximum(lab[y == m + 1], 0), minlength=T.shape[1])
    n = T.sum(1); P = T[:, 1:] / np.maximum(n, 1)[:, None]; P = P[n > 0]; i, j = linear_sum_assignment(-P); a = P[i, j].sum() / len(P)
    i, j = linear_sum_assignment(-T[:, 1:]); return a, T[:, 1:][i, j].sum() / n.sum()
def marks(tr, end, live):
    s = score(tr, end, live); a, b = scores(tr, live), scores(tr, end)
    return [a[0], b[0], a[1], b[1], s["found"], s["borders"], s["false"]]
WHAT = ["live, every layer", "end, every layer", "live, time", "end, time", "borders found", "borders", "false borders"]
log, lin, whole, pick_one = "log", "lin", "whole", "one of"
def draw(space, tries=TRIES, seed=0):
    r = np.random.RandomState(seed); out = [{k: (v[0] if v[-1] != pick_one else v[0][0]) for k, v in space.items()}]
    for _ in range(tries - 1):
        q = {}
        for k, v in space.items():
            if v[-1] == pick_one: q[k] = v[0][r.randint(len(v[0]))]; continue
            d, a, b, how = v; u = r.rand(); z = a + u * (b - a) if how == lin else a * (b / a) ** u; q[k] = int(round(z)) if how == whole else float(z)
        out.append(q)
    return out
def judge(S, recs, real):
    """S: tries x sessions x marks -> held-out marks of every session, tries used, best try over all"""
    m = S[:, :, 0]
    def best(without):
        ok = np.array([not set(r) & set(without) for r in recs]); v = [m[:, part].mean(1) for part in (ok & real, ok & ~real) if part.any()]; return int(np.argmax(np.mean(v, 0)))
    at = np.array([best(r) for r in recs]); return S[at, np.arange(len(recs))], at, best(())
def average(H, real): return .5 * H[real].mean(0) + .5 * H[~real].mean(0)
if __name__ == "__main__":
    from label_score import compare
    tt = [t for t in traces() if t.parts]; r = np.random.RandomState(1); worst = 0.
    for t in tt:                                      # the second scorer against the scorer of the app, on random and real answers
        for lab in (t.va_live, t.va_end, r.randint(0, 5, t.n), np.repeat(r.randint(0, 9, t.n // 50 + 1), 50)[:t.n]): worst = max(worst, abs(scores(t, lab)[1] - compare(t.parts, lab, t.heard.times).right))
    print("largest difference between the two scorers:", worst)
    real = np.array([t.kind == "real" for t in tt]); c = lambda t: t.contact_live[:t.n]
    B = {"always the same number": lambda t: c(t) * 1, "a coin every 10 ms": lambda t: c(t) * r.randint(1, 3, t.n), "a new number every second": lambda t: c(t) * np.minimum(1 + np.arange(t.n) // 100, 8), "cut in the middle of the contact": lambda t: c(t) * (1 + (np.arange(t.n) > np.median(np.flatnonzero(c(t))))), "perfect answer": lambda t: truth(t)[0], "perfect, where VA hears contact": lambda t: truth(t)[0] * c(t)}
    for n, f in B.items():
        v = np.array([scores(t, f(t)) for t in tt]); print(f"{n:34s} every layer %.3f  time %.3f   (5 recordings %.3f, glued %.3f)" % (*average(v, real), v[real, 0].mean(), v[~real, 0].mean()))
