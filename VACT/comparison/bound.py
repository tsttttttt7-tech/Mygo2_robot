from fourth import *
if __name__ == "__main__":
    load(); grow(); prepare(); tt = traces(); un = [k for k, t in enumerate(tt) if t.kind == "order"]; A = np.concatenate([methods.X["texture"][k][(tt[k].visit > 0) & (tt[k].w > .05)] for k in un]); np.set_printoptions(precision=1, suppress=True)
    B = {p: (np.percentile(A, p, 0), np.percentile(A, 100 - p, 0)) for p in (.5, .1, 0)}; B.update({f'x{f}': (B[.5][0] * f, B[.5][1] * f) for f in (1.25, 1.5)}); raw = methods.X["texture"]
    for p, (a, b) in B.items(): print(p, a, b)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    def go(j):
        p, R = j; methods.X["texture"] = raw if p is None else [np.clip(x, *B[p]) for x in raw]; import lab; lab._mix.clear(); return j, values(lambda k: run4(APP, k, R=R))
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for n, v in pool.map(go, [(.1, 0), (0, 0), ('x1.25', 0), ('x1.5', 0), ('x1.25', 10), (.1, 10)]): show(str(n), v)
    pickle.dump(B, open(os.path.join(CACHE, "bounds.pkl"), "wb"))
