"""Do the hints in config.py and README move things in the direction that they say?"""
from last import *
def count(q):
    b = n = 0
    for k in range(len(traces())):
        e, _ = VACT(q, k); on = e > 0; b += int(((e[1:] != e[:-1]) & on[1:] & on[:-1]).sum()); n += len(set(e[on]))
    return b, n
if __name__ == "__main__":
    load(); prepare(); J = [("standard", APP)] + [(f"{a} {b}", {**APP, a: b}) for a, b in (("scale", 1.), ("scale", .5), ("votes", 10.), ("votes", 40.), ("shortest", 120), ("pop", 2.), ("pop", 6.), ("pop", 99.), ("new", 6.), ("new", .5), ("again", 20.), ("new2", 6.), ("new2", .5))]
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as pool:
        for (n, _), r in zip(J, pool.map(count, [q for _, q in J])): print(f"{n:16s} borders inside insertions {r[0]:4d}  tissues {r[1]}")
