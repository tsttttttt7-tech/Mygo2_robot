"""VACT 2 on the bench: exactly the code of the app (teach.py, known_tissues.py), nothing copied.
 untaught: VACT as delivered before. taught: learns from the marked recordings that are not judged, tests itself on them, and only if it is better
 than untaught there, it uses the known tissues."""
from registry import *
import importlib.util as _u
_p = os.path.abspath(os.path.join(HOME, "..", "vact", "VA"))
def _app(name, path=_p):
    s_ = _u.spec_from_file_location(name, os.path.join(path, name + ".py")); m = _u.module_from_spec(s_); sys.modules[name] = m; s_.loader.exec_module(m); return m
K = _app("known_tissues"); _s = {}
def prepare_sounds(ks):
    import subprocess, tempfile; ks = [k for k in ks if k not in _s]
    with tempfile.TemporaryDirectory(dir=CACHE2) as d:
        a, b = os.path.join(d, "in.pkl"), os.path.join(d, "out.pkl"); pickle.dump([tuple(np.asarray(v) for v in traces()[k].heard) + (traces()[k].parts or [],) for k in ks], open(a, "wb")); subprocess.run([sys.executable, os.path.join(HOME, "vact_hear.py"), a, b], check=True)
        for k, (q, live, end) in zip(ks, pickle.load(open(b, "rb"))): _s[k] = K.Sound(*q), live, end
_t = {}
def lesson_of(k):
    ks = tuple(teachers(k))
    if ks not in _t: _t[ks] = K.teach([_s[j][0] for j in ks], [_s[j][1] for j in ks], [traces()[j].recs for j in ks])
    return _t[ks]
def vact1(k): return _s[k][2], _s[k][1]
def vact2(k):
    t = lesson_of(k); NAMES[k] = {}
    if not t.trusted: return vact1(k)
    NAMES[k] = {i + 1: m for i, m in enumerate(t.model.names)}; return K.follow(t.model, _s[k][0])
def vact2_always(k): t = lesson_of(k); NAMES[k] = {i + 1: m for i, m in enumerate(t.model.names)}; return K.follow(t.model, _s[k][0])
def register(E, ks): prepare_sounds(ks); E["VACT 1 (without help)"] = vact1; E["VACT 2 (taught, tests itself)"] = vact2; E["VACT 2 (always taught, no self-test)"] = vact2_always
if __name__ == "__main__":
    load(); ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; real = np.array([traces()[k].kind == "real" for k in ks]); E = {}; register(E, ks); out = {}
    for name, f_ in {"VA as delivered": lambda k: (traces()[k].va_end, traces()[k].va_live), **E}.items(): v = np.array([marks(traces()[k], *f_(k)) for k in ks]); out[name] = v; print(f"{name:40s} live %.3f end %.3f time %.3f" % tuple(average(v, real)[:3]), flush=True)
    for a, b in _t.items(): print(a, b.trusted, round(b.names_right, 3), round(b.sorted_right, 3))
    pickle.dump(out, open(os.path.join(CACHE2, "vact_old.pkl"), "wb"))
