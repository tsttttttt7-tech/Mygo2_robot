"""VACT with confirmation: a pop is only a suspicion. The sound before and after it must differ, or it is dropped.
 New settings: confirm (how different), wait (how many frames until it is dropped), sure (a pop this strong counts at once)."""
from vote_try import *; import fourth, third, time
SPACE_V = {a: b for a, b in P["VACT without marks"]["space"].items()}
SPACE3 = {**SPACE_V, "confirm": (1.5, .0, 6., lin), "wait": (30, 6, 90, whole), "sure": (8., 4., 12., lin), "after": (8, 4, 25, whole)}
def confirming(cls):
    class Confirm(cls):
        def begin(self, first): super().begin(first); self.cand = None
        def step(self, t, x=None, w=0., pop=0.):
            if self.q3 is None: return super().step(t, x, w, pop)
            q = self.q3; ask = pop if pop > q["sure"] else 0.; start = self._start; super().step(t, x, w, ask)
            if pop > self._pop and ask == 0. and t - 3 - self._first >= 0 and self.cand is None: self.cand = t - 3
            if self.cand is not None:
                c = self.cand
                if self._start != start or t - c > q["wait"] or c - self._start < self._shortest: self.cand = None; return
                a, b, e = self._start - self._first, c - self._first, t + 1 - self._first; w1, w2 = self._weight[b] - self._weight[a], self._weight[e] - self._weight[b]
                if e - b >= q["after"] and w1 > .5 and w2 > .5:
                    d = (self._sum[b] - self._sum[a]) / w1 - (self._sum[e] - self._sum[b]) / w2; v = float((d * d / (1. + self._noise * (1 / w1 + 1 / w2))).mean())
                    if v > q["confirm"]: self.cand = None; self._close(c, t); self._number = self._which(t + 1); self._put(self._start, t + 1, self._number)
    return Confirm
Conf = confirming(fourth.Ramp); Conf.q3 = None; SOUNDS3 = [("texture",), ("texture", "lbp"), ("texture", "hog"), ("texture", "packet"), ("lbp",)]
def vact3(q, k):
    """the VACT of the app (fourth.run4 with its repairs), with the new rule for pops. q without "confirm" = exactly as before"""
    third.Again = Conf; Conf.R, Conf.p = 10, 1.; Conf.q3 = q if "confirm" in q else None; s_ = tuple(q.get("sounds", ("texture",))); make = third.third(s_, [(s_[0],), ("va",)])[0]; keep = tt[k]; tt[k] = fourth.without_lost(k)
    try: return make(q, k)
    finally: tt[k] = keep
def setting(seed):
    r = np.random.RandomState(seed); q = {}; sp = SPACE3 if seed % 3 else SPACE_V
    for a, (d_, lo, hi, how) in sp.items(): z = lo + r.rand() * (hi - lo) if how == lin else lo * (hi / lo) ** r.rand(); q[a] = int(round(z)) if how == whole else float(z)
    q["sounds"] = SOUNDS3[0] if r.rand() < .5 else SOUNDS3[r.randint(len(SOUNDS3))]; return q
def one_(seed): q = setting(seed) if isinstance(seed, int) else seed; return seed, q, np.array([quick(*Y[i], np.asarray(vact3(q, k)[1][:tt[k].n], np.int64)) for i, k in enumerate(KS_)], np.float32)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp; fourth.prepare(); t0 = time.time(); q = {a: b[0] for a, b in SPACE_V.items()}; a = [vact3(q, k)[1] for k in KS_[:12]]; print("time for 12 sessions", round(time.time() - t0, 2)); b = [P["VACT without marks"]["make"](q, k)[1] for k in KS_[:12]]; print("without the new rule exactly the old VACT:", all((x == y).all() for x, y in zip(a, b)))
    q3 = {**q, "confirm": 0., "wait": 30, "sure": 0., "after": 4}; print("every pop is sure = old VACT:", all((vact3(q3, k)[1] == y).all() for k, y in zip(KS_[:12], b)))
    if len(sys.argv) > 2:
        lo, hi = int(sys.argv[1]), int(sys.argv[2])
        with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: R1 = list(pool.map(one_, range(lo, hi), chunksize=4))
        pickle.dump(R1, open(os.path.join(CACHE2, f"confirm_{lo}_{hi}.pkl"), "wb")); print(len(R1), "settings", round(time.time() - t0), "s")
