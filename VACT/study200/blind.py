"""The blind test. Fixed before the new recordings were opened: nothing here can be tuned on them.
 open   : unpack, front end, features (once)
 run    : every method with the settings that were best on ALL old marked sessions; taught methods learn from the other new recordings
 The layers are named in the order of the folder name: "apple squishy 1" -> first label = apple, second = squishy."""
from extra import *
import extra, time, glob, zipfile
from tune200 import OUT2, safe
from labels import labels_of
NEWDIR = os.path.join(CACHE2, "new"); ZIP = os.environ.get("NEW_RECORDINGS", "")
def words(folder):
    known = ("apple", "squishy", "rubber", "foam", "sponge", "cardboard", "paper", "orange"); return [w for w in folder.lower().replace(",", " ").split() if w in known]
def recordings(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "**", "raw_adc.npy"), recursive=True)):
        name = os.path.basename(os.path.dirname(p)); lab = labels_of(p); mats = words(name); parts = None
        if lab: assert len(lab) == len(mats), (name, lab, mats); parts = [(m, a / RATE, b / RATE) for (k, a, b), m in zip(lab, mats)]
        out.append(bench.Session(name, "new" if parts else "new, no marks", (1000 + len(out),), load_recording(p), parts, None))
    return out
def chosen(n):
    d = pickle.load(open(f"{OUT2}/{safe(n)}.pkl", "rb")); ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; H, at, b = judge(d["marks"], [traces()[k].recs for k in ks], np.array([traces()[k].kind == "real" for k in ks])); return d["tries"][b], H
def start(pkl):
    import registry; load(); add_ready(pickle.load(open(pkl, "rb"))); ks = [k for k in range(57, len(traces())) if traces()[k].parts]; registry.TEACH = lambda k: [j for j in ks if j != k]; return ks
def one(n):
    t0 = time.time()
    try:
        if n == "VA (as delivered)": run = lambda k: (traces()[k].va_end, traces()[k].va_live)
        elif n in EXTRA: run = EXTRA[n]
        else: q = chosen(n)[0]; run = lambda k: P[n]["make"](q, k)
        out = []
        for k in KS: e, l = run(k); out.append((marks(traces()[k], e, l), np.asarray(l[:traces()[k].n], np.int8), np.asarray(e[:traces()[k].n], np.int8), dict(NAMES.get(k, {})) if P.get(n, {}).get("taught") else None))
        return n, out, time.time() - t0, ""
    except Exception: import traceback; return n, None, 0, traceback.format_exc()[-600:]
EXTRA = {}
def baselines():
    one_ = lambda k: traces()[k].contact_live[:traces()[k].n] * 1; EXTRA["BASELINE always the same number"] = lambda k: (one_(k), one_(k))
    def half(k): c = one_(k); m = np.median(np.flatnonzero(c)); v = c * (1 + (np.arange(c.size) > m)); return v, v
    EXTRA["BASELINE cut in the middle (cheats: knows the end)"] = half
    EXTRA["BASELINE no borders, only insertions"] = lambda k: M.nothing({"new": 1.}, k)
if __name__ == "__main__":
    import blind; from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp
    if sys.argv[1] == "open":
        src = sys.argv[2] if len(sys.argv) > 2 else None; pkl = sys.argv[3] if len(sys.argv) > 3 else os.path.join(CACHE2, "new.pkl")
        if src is None: os.makedirs(NEWDIR); zipfile.ZipFile(ZIP).extractall(NEWDIR); src = NEWDIR
        ss = recordings(src); print([(s_.name, s_.kind, s_.parts) for s_ in ss])
        with ProcessPoolExecutor(4) as pool: pickle.dump(list(pool.map(extra.prep, ss)), open(pkl, "wb"))
    else:
        pkl = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CACHE2, "new.pkl"); KS = start(pkl); baselines()
        import vact2; vact2.register(EXTRA, KS)
        for k in range(len(traces())):
            for q in SETS: sets(q, k)
        names = [n for n in P if os.path.exists(f"{OUT2}/{safe(n)}.pkl")] + ["VA (as delivered)"] + list(EXTRA); res = {}
        with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
            for j in as_completed([pool.submit(one, n) for n in names]):
                n, out, dt, err = j.result(); res[n] = out
                if err: print("<<<<", n, err, flush=True)
        pickle.dump(res, open(pkl.replace(".pkl", "_results.pkl"), "wb")); print(len(res), "methods on", len(KS), "recordings")
