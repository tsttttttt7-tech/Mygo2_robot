"""Every method gets the same number of tries on the 45 marked sessions. All results are kept; the choice
of the settings happens later, and never with the recording that is judged (choose.py)."""
from methods import *
import time
TRIES = int(os.environ.get("TRIES", 40))
OUT = os.path.join(CACHE, "tries"); os.makedirs(OUT, exist_ok=True)
def work(job):
    name, part = job; load(); make, space = ALL.get(name) or ALONE[name]; qs = draw(space, TRIES)[part::4]; marked = [k for k, t in enumerate(traces()) if t.parts]
    t0 = time.time(); r = np.array([[list(score(traces()[k], *make(q, k)).values()) for k in marked] for q in qs]); return name, part, r, time.time() - t0
def safe(n): return "".join(c if c.isalnum() else "_" for c in n)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    load(); traces(); names = [n for n in ({**ALL, **ALONE}) if (ALL.get(n) or ALONE.get(n)) and (("| alone" in n) == ("alone" in sys.argv[1:])) and not os.path.exists(f"{OUT}/{safe(n)}.pkl")]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        got = {}
        for j in as_completed([pool.submit(work, (n, p)) for n in names for p in range(4)]):
            n, p, r, dt = j.result(); got.setdefault(n, {})[p] = (r, dt)
            if len(got[n]) == 4:
                a = np.zeros((TRIES,) + r.shape[1:])
                for q in range(4): a[q::4] = got[n][q][0]
                pickle.dump(dict(scores=a, tries=draw((ALL.get(n) or ALONE[n])[1], TRIES)), open(f"{OUT}/{safe(n)}.pkl", "wb"))
                m = a[:, :, :2].mean(2); v = .5 * m[:, :5].mean(1) + .5 * m[:, 5:].mean(1)
                print(f"{n:30s} default {v[0]:.3f} best {v.max():.3f}  real {m[v.argmax(), :5].mean():.3f} glued {m[v.argmax(), 5:].mean():.3f}  {sum(g[1] for g in got[n].values()):.0f}s", flush=True)
