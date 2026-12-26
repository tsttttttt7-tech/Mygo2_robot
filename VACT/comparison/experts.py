"""VACT, prototype: several experts judge "same tissue or not?", and none of them can overrule the others."""
from lab import *
from tissue_groups import keep_numbers
@nb.njit(cache=True)
def _fast(sound, wob, mean, var, k, wide, groups, clip):
    d = sound.size; out = np.zeros(k)
    for i in range(k):
        for g in range(groups.size):
            l = 0.
            for j in range(groups[g], groups[g + 1] if g + 1 < groups.size else d):
                v = var[i, j] + wob[j]; w = v + wide[j]; q = sound[j] - mean[i, j]; l += .5 * (np.log(w / v) - q * q * (1 / v - 1 / w))
            out[i] += min(max(l, -clip), clip)
    return out
class Experts(Layers):
    order = 0.; every = False; groups = None; clip = 6.; look = True                     # groups: where every expert's numbers begin
    def _proof(self, d2, v, wide):
        """expert by expert: log-odds "this tissue" against "another one", limited to +-clip; summed. rows = cases"""
        w = v + wide; l = .5 * (np.log(w / v) - d2 * (1 / v - 1 / w)); return np.clip(np.add.reduceat(l, self.groups, axis=-1), -self.clip, self.clip).sum(-1)
    def _which(self, end):
        a, b = self._start - self._first, end - self._first; weight = self._weight[b] - self._weight[a]
        if weight <= 1e-9: return max(self._number, 1)
        s = (self._sum[b] - self._sum[a]) / weight; k = self._known; sc = np.full(k + 1, -1e300)
        if k:
            sc[:k] = _fast(s, 1. + self._noise / weight, self._mean, self._var, k, 2 * self._between, self.groups, self.clip)
            if self._before: sc[self._before - 1] -= self._again
            if self.order:
                for i in range(k):
                    if i + 1 != self._before and (self._before, i + 1) not in self._after(): sc[i] -= self.order
        if k < self._most: sc[k] = self._new
        if 0 < self._number <= k + 1: sc[self._number - 1] += HOLD
        return int(np.argmax(sc)) + 1
    def _after(self): return {(0 if a is None or a.insertion != b.insertion else a.number, b.number) for a, b in zip([None] + self._layers[:-1], self._layers)}
    def _close(self, last, noticed):
        super()._close(last, noticed)
        if self.every and last != noticed and len(self._layers) > 2: self._second_look(); self._before = self._layers[-1].number
    def end(self, last, t):
        super().end(last, t)
        if self.look and len(self._layers) > 1: self._second_look()
    def _second_look(self):
        """all finished layers again: which grouping fits best to all pairs?"""
        L = self._layers[-60:]; n = len(L); x = np.array([a.sound for a in L]); v = 1 + self._noise / np.array([a.weight for a in L])[:, None]
        S = self._proof((x[:, None] - x[None]) ** 2, v[:, None] + v[None], 2 * self._between) - self._new
        for i in range(1, n):
            if L[i].insertion == L[i - 1].insertion: S[i, i - 1] -= self._again; S[i - 1, i] -= self._again
        np.fill_diagonal(S, 0); old = np.array([a.number for a in L]); best = None
        for start in (old, np.arange(1, n + 1)):
            lab = start.copy()
            for _ in range(100):
                moved = False
                for i in range(n):
                    g = np.bincount(lab, S[i], n + 2); g[0] = -1e9; free = np.setdiff1d(np.arange(1, n + 2), lab)[:1]; used = np.unique(lab); q = np.full(n + 2, -1e9); q[used] = g[used]; q[free] = 0.
                    if lab[i] in used and (lab == lab[i]).sum() == 1: q[lab[i]] = 0.
                    j = int(q.argmax())
                    if q[j] > q[lab[i]] + 1e-6: lab[i] = j; moved = True
                if not moved and not self._merge(lab, S, 1e-6): break
            while np.unique(lab).size > self._most: self._merge(lab, S, -1e9)
            val = sum(S[np.ix_(lab == a, lab == a)].sum() for a in np.unique(lab)) / 2
            if best is None or val > best[0] + 1e-6: best = (val, lab)
        lab = np.unique(best[1], return_inverse=True)[1].reshape(-1) + 1; new = keep_numbers(lab, np.minimum(old, self._most), np.array([a.last - a.first for a in L], float), self._most)
        if (new != old).any():
            for a, q in zip(L, new): a.number = int(q)
            u = sorted({a.number for a in self._layers})[:self._most]                        # the numbers have no gaps
            for a in self._layers: a.number = u.index(a.number) + 1 if a.number in u else self._most; self._put(a.first, a.last, a.number)
            self._relearn(len(u))
    @staticmethod
    def _merge(lab, S, least):
        """join the two groups that fit best, if that gains more than `least`"""
        u = np.unique(lab)
        if len(u) < 2: return False
        Z = (lab[:, None] == u).astype(float); M = Z.T @ S @ Z; np.fill_diagonal(M, -1e18); a, b = np.unravel_index(M.argmax(), M.shape)
        if M[a, b] <= least: return False
        lab[lab == u[b]] = u[a]; return True
    def _relearn(self, k):
        self._forget_tissues()
        for q in range(1, k + 1):
            for a in self._layers:
                if a.number == q: self._learn(a)
def experts(sets, finder=None, clip=True, look=True, scale=(1., .5, 1.6, log), push=False, order=0., popvotes=0., every=False, minimum=None):
    """sets: the experts; finder: the feature sets in which CUSUM looks for borders (None = all)"""
    space = {**CUSUM, "scale": scale, **LAYER}
    if clip: space["clip"] = RAD(6., 2., 25.)
    def make(q, k):
        tr = traces()[k]; every = tuple(dict.fromkeys(sets + (finder or ()))); x, no, be, L = mixed(every, k); s2 = q["scale"] ** 2; no, be = no * s2, be * s2; sizes = [methods.T[n]["noise"].size for n in every]; at = np.r_[0, np.cumsum(sizes)]
        use = np.concatenate([np.arange(at[i], at[i + 1]) for i, n in enumerate(every) if n in (finder or sets)]); d = sum(methods.T[n]["noise"].size for n in sets)
        z = Part(no[use], q["limit"], q["votes"], q["smooth"]); z.use = use; z.pops, z.weight, z.pushed = np.r_[np.zeros(3), tr.pop[:tr.n]], popvotes, tr.pushed if push else None
        m = Experts(z, no, be, q["new"], int(q["shortest"]), q["again"], q["pop"], MOST, LEAST, MATCH); m.groups, m.clip, m.look = np.array(at[:-1][:len(sets)]), q.get("clip", 1e9), look; m.order, m.every = order, every
        if d < no.size: m._between = m._between.copy(); m._between[d:] = 1e-9
        return follow(tr, m, x * q["scale"], L)
    return make, space
class Part(PopCusum):
    use = None
    def step(self, t, x, w): return super().step(t, x[self.use], w)
if __name__ == "__main__":
    C, H, E, A = "va", "haralick", "emission", "lbp"
    jobs = {"har numbering, no look": experts((H,), look=False), "har numbering, look": experts((H,)), "color+har+emission, no look": experts((C, H, E), look=False), "color+har+emission, look": experts((C, H, E)), "color+har+emission, look, no clip": experts((C, H, E), clip=False),
            "har+emission, look": experts((H, E)), "color+har+emission, border by har": experts((C, H, E), (H,)), "color+har+emission, border by lbp": experts((C, H, E), (A,)), "color+lbp+har, look": experts((C, A, H))}
    r = run_all(jobs, int(os.environ.get("TRIES", 32))); pickle.dump(r, open(os.path.join(CACHE, "experts.pkl"), "wb"))
