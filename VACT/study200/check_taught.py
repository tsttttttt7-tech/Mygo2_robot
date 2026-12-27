"""Is every classifier implemented right? 1) three clear groups must be told apart (new points), 2) a ring inside a ring for those that
can bend, 3) exact comparison with batch solutions of scikit-learn where theory says that they are equal."""
import numpy as np, sys, time
from taught_list import TAUGHT
from core import draw
import taught as t
def data(n, seed, kind="groups"):
    r = np.random.RandomState(seed); y = r.randint(0, 3, n)
    if kind == "groups": M = np.random.RandomState(5).randn(3, 7) * 1.6; return M[y] + r.randn(n, 7) * .8, y
    y = r.randint(0, 2, n); a = r.rand(n) * 6.283; R = np.where(y == 0, .5, 2.) + r.randn(n) * .2; return np.c_[R * np.cos(a), R * np.sin(a)], y
if __name__ == "__main__":
    A, a = data(900, 1); B, b = data(300, 2); m, s = A.mean(0), A.std(0); A, B = (A - m) / s, (B - m) / s; C, c = data(1500, 3, "ring"); D, d = data(300, 4, "ring"); bad = []; part = int(sys.argv[1]) if len(sys.argv) > 1 else None
    for i, (n, (cls, space, src, _)) in enumerate(TAUGHT.items()):
        if part is not None and i % 4 != part: continue
        q = draw(space, 1)[0]
        try:
            t0 = time.time(); z = cls(q, 7, 3); [z.learn(x, int(y)) for x, y in zip(A, a)]; t1 = time.time(); g = np.mean([z.which(x) == y for x, y in zip(B, b)]); t2 = time.time(); z = cls(q, 2, 2); [z.learn(x, int(y)) for x, y in zip(C, c)]; h = np.mean([z.which(x) == y for x, y in zip(D, d)])
            print(f"{n:32s} groups {g:.3f} ring {h:.3f}  learn {1e3 * (t1 - t0) / 900:.2f} ms ask {1e3 * (t2 - t1) / 300:.2f} ms  {'' if g > .9 else '<<<<<< BAD'}", flush=True)
        except Exception as e: print(f"{n:32s} <<<<<< {type(e).__name__}: {str(e)[:150]}", flush=True)
    if not part:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L, QuadraticDiscriminantAnalysis as Q; from sklearn.linear_model import Ridge; from sklearn.neighbors import NearestCentroid
        def own(cls, p, K=3): z = cls(p, 7, K); [z.learn(x, int(y)) for x, y in zip(A, a)]; return z
        z = own(t.Lda, {"shrink": 1e-12}); w = L().fit(A, a); v = np.array([z.value(x) for x in B]); u = w.decision_function(B); print("LDA = scikit-learn, largest difference", np.abs((v - v.mean(1)[:, None]) - (u - u.mean(1)[:, None])).max())
        z = own(t.Qda, {"shrink": 1e-12}); print("QDA = scikit-learn, same answers", np.mean([z.which(x) for x in B] == Q().fit(A, a).predict(B)))
        z = own(t.Rls, {"ridge": 1.}); E = np.c_[np.ones(len(A)), A]; W = np.linalg.solve(E.T @ E + np.eye(8), E.T @ np.eye(3)[a]); print("RLS = ridge regression, largest difference", np.abs(z.W - W).max())
        z = own(t.OsElm, {"neurons": 50, "ridge": 1., "steep": 1.}); E = np.array([z.lift(x) for x in A]); W = np.linalg.solve(E.T @ E + np.eye(50), E.T @ np.eye(3)[a]); print("OS-ELM = batch, largest difference", np.abs(z.W - W).max())
        z = own(t.Ncm, {}); print("Nearest class mean = scikit-learn", np.mean([z.which(x) for x in B] == NearestCentroid().fit(A, a).predict(B)))
        class Big(t.Krls): B = 10 ** 9
        z = Big({"width": 1., "eta": -1., "ridge": .1}, 7, 3); [z.learn(x, int(y)) for x, y in zip(A[:150], a[:150])]; K = np.exp(-((A[:150, None] - A[None, :150]) ** 2).mean(2) / 2); W = np.linalg.solve(K + .1 * np.eye(150), np.eye(3)[a[:150]]); print("Kernel RLS = kernel ridge, largest difference", np.abs(z.A - W).max())
        G = t.Bayes({}, 7, 3); from sklearn.naive_bayes import GaussianNB; [G.learn(x, int(y)) for x, y in zip(A, a)]; g = GaussianNB().fit(A, a); print("Naive Bayes: means/variances differ by", np.abs(G.M - g.theta_).max(), np.abs(G.V - g.var_).max())
