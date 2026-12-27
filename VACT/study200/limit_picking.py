"""What does picking with the answers do? The best of many tries for every single recording, and the same with random borders that do not listen"""
from beam_search import *
S2 = np.array([r[2] for p in ("beam_0_1600.pkl", "confirm_0_900.pkl") for r in pickle.load(open(os.path.join(CACHE2, p), "rb"))]); A = np.vstack([S1, S2]); f = lambda o: ((o[group == 0].mean() + o[group == 1].mean()) / 2 + o[group == 2].mean()) / 2; r = np.random.RandomState(0); rnd = []
print("all %d together: %.3f; the methods alone: %.3f" % (len(A), f(A.max(0)), f(S1.max(0))))
for i, k in enumerate(KS_):
    c = tt[k].contact_live[:tt[k].n]; at = np.flatnonzero(c); b = 0
    for _ in range(900): z = np.zeros(tt[k].n, np.int64); K_ = r.randint(1, 5); z[at] = 1 + np.searchsorted(np.sort(r.choice(at, K_ - 1, replace=False)), at, side="right") if K_ > 1 else 1; b = max(b, quick(*Y[i], z))
    rnd.append(b)
print("random borders, 900 throws: %.3f" % f(np.array(rnd)))
