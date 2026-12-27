"""Adds sessions (artificial or new recordings) to the bench: front end, all features."""
from registry import *
import features
from causal import acf
def prep(s_): tr = make_trace(s_); x = s_.piece.signal; return tr, features.compute((0, tr, x))[1], sounds.compute((tr, x)), acf(tr, x)
def add(ss):
    import extra; from concurrent.futures import ProcessPoolExecutor
    load(); tt = traces(); first = len(tt)
    with ProcessPoolExecutor(4) as pool: got = list(pool.map(extra.prep, ss))
    add_ready(got); return list(range(first, len(tt)))
def add_ready(got):
    load(); X, T, tt = M.X, M.T, traces()
    for tr, fe, so, ac in got:
        tt.append(tr); X["va"].append(tr.G @ VA_DIRECTIONS); X["picture"].append(features.picture(tr)); M.ACF.append(ac)
        for a in fe: X[a].append((fe[a] - T[a]["mu"]) @ T[a]["to"])
        for a in so: X[a].append((so[a] - T[a]["mu"]) @ T[a]["to"])
        p, q = X["va"][-1], X["rocket"][-1]; X["both"].append(np.hstack([np.r_[np.repeat(p[:1], 8, 0), p[:-8]], .8 * q]))
