"""VACT without pops, 32 tries, held out."""
from final_vact import *
from tune import OUT, safe
SP2 = {k: v for k, v in SP.items() if k != "pop"}
def _h(job):
    p, tries = job; tt = traces(); marked = [k for k, t in enumerate(tt) if t.parts][:45]; return p, np.array([[list(score(tt[k], *VACT({**q, "pop": 1e9}, k)).values()) for k in marked] for q in draw(SP2, tries)[p::4]])
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    load(); prepare(); a = np.zeros((32, 45, 5))
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for p, r in pool.map(_h, [(p, 32) for p in range(4)]): a[p::4] = r
    pickle.dump(dict(scores=a, tries=draw(SP2, 32)), open(f"{OUT}/{safe('VACT | alone')}.pkl", "wb")); s_ = choose.held_out(a)[0]; print("VACT without pops: live real %.3f glued %.3f" % (s_[:5, 1].mean(), s_[5:, 1].mean()))
