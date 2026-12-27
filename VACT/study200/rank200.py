"""freeze: which methods, which settings, old score -> frozen.json (before the new recordings are opened)
   final : old + blind -> ranking.csv

THE RANKING, fixed before the new recordings were opened
  A = old recordings, live, every layer counts the same, settings chosen without the judged recording (mean of 5 recordings and of 40 glued sessions)
  B = new marked recordings, live, every layer counts the same (mean over the recordings), settings from the old ones
  Score = (A + B) / 2.   Shown: the best 200.   Baselines are shown, but have no place.
  A method that behaves exactly like another one in all 45 old sessions is left out. So is a method that used the future, and a border finder,
  clusterer or classifier that failed the function test (check_all.py). 
  VACT 2 has one place (its A is that of VACT without marks, because its self-test refuses the marks of the old recordings). VACT without marks has
  its own place: old settings from the same 24 tries as everybody (A), and the app as it is (B)."""
from registry import *
from tune200 import OUT2, safe
import json, csv, hashlib, check_all
def old():
    load(); ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; recs = [traces()[k].recs for k in ks]; real = np.array([traces()[k].kind == "real" for k in ks]); out = {}
    for n in P: d = pickle.load(open(f"{OUT2}/{safe(n)}.pkl", "rb")); H, at, b = judge(d["marks"], recs, real); out[n] = dict(H=H, settings=d["tries"][b], best=d["marks"][b])
    return out, recs, real
def boot_old(H, recs, real, rounds=2000, seed=0):
    """uncertainty: which recordings happened to be there? Whole recordings are drawn again"""
    r = np.random.RandomState(seed); out = []; m = H[:, 0]
    for _ in range(rounds):
        c = np.bincount(r.randint(0, 5, 5), minlength=5); w = np.array([np.prod([c[a] for a in q]) for q in recs], float)
        if (w * real).sum() == 0 or (w * ~real).sum() == 0: continue
        out.append(.5 * (w * real * m).sum() / (w * real).sum() + .5 * (w * ~real * m).sum() / (w * ~real).sum())
    return np.array(out)
def plain(q): return {a: (list(b) if isinstance(b, tuple) else b if isinstance(b, (str, int)) else float(b)) for a, b in q.items()}
if __name__ == "__main__" and sys.argv[1] == "freeze":
    O, recs, real = old(); seen = {}; twins = []; keep = []
    order = sorted(P, key=lambda n: (P[n]["kind"] == "hybrid", list(P).index(n)))
    for n in order:
        key = np.round(np.r_[O[n]["best"].ravel()], 9).tobytes()
        if key in seen: twins.append((n, seen[key]))
        else: seen[key] = n; keep.append(n)
    looks = {a: b for a, (b, c) in pickle.load(open(os.path.join(CACHE2, "online.pkl"), "rb")).items()}; bad = [n for n in keep if looks.get(n, 0)]
    test = {n: v[0] for n, v in pickle.load(open(os.path.join(CACHE2, "function_test.pkl"), "rb")).items()}
    weak = [n for n in keep if test[n] < .8]; ok_ = ("sound description + CUSUM", "hybrid"); listens = ("Needle force model", "Only the pops"); wrong = [n for n in weak if P[n]["kind"] not in ok_ and n not in listens]; assert not wrong, wrong
    F = {n: dict(kind=P[n]["kind"], source=P[n]["source"], taught=P[n]["taught"], function_test=round(float(test[n]), 3), old_live=round(float(average(O[n]["H"], real)[0]), 4), settings=plain(O[n]["settings"])) for n in sorted(keep, key=lambda n: -average(O[n]["H"], real)[0]) if n not in bad}
    json.dump(dict(rules=__doc__, zip_sha256=open(os.path.join(HOME, "blind", "sha256.txt")).read().split()[0], twins_left_out=twins, looked_ahead=bad, failed_function_test=FAILED + ["Stochastic gradient tree"], methods=F), open(os.path.join(HOME, "frozen.json"), "w"), indent=1)
    print(len(P), "candidates,", len(F), "frozen; twins:", twins, "bad:", bad); [print(f"{i + 1:3d} {v['old_live']:.3f} {n} [{v['kind']}]") for i, (n, v) in enumerate(F.items()) if i < 40 or i > len(F) - 8]
if __name__ == "__main__" and sys.argv[1] == "final":
    Z = json.load(open(os.path.join(HOME, "frozen.json"))); O, recs, real = old(); pkl = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CACHE2, "new_results.pkl"); N = pickle.load(open(pkl, "rb")); va = pickle.load(open(os.path.join(CACHE2, "vact_old.pkl"), "rb")); rows = []
    def row(n, kind, source, taught, H, new, place=True): rows.append(dict(name=n, kind=kind, source=source, taught=taught, place=place, A=average(H, real)[0], B=np.mean([q[0][0] for q in new]), A_time=average(H, real)[2], B_time=np.mean([q[0][2] for q in new]), B_end=np.mean([q[0][1] for q in new]), H=H, each=np.array([q[0][0] for q in new]), new=new))
    for n, v in Z["methods"].items():
        if n == "VACT without marks": row("VACT without marks", v["kind"], "own", False, O[n]["H"], N["VACT 1 (without help)"]); row("VACT 2", "hybrid", "own", True, O[n]["H"], N["VACT 2 (taught, tests itself)"])
        else: row(n, v["kind"], v["source"], v["taught"], O[n]["H"], N[n])
    row("VA as delivered", "hybrid", "the app VA", False, va["VA as delivered"], N["VA (as delivered)"], False)
    load(); ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; one_ = lambda k: traces()[k].contact_live[:traces()[k].n] * 1
    def half(k): c = one_(k); return c * (1 + (np.arange(c.size) > np.median(np.flatnonzero(c))))
    for n, f_ in (("BASELINE always the same number", lambda k: (one_(k),) * 2), ("BASELINE cut in the middle (cheats: knows the end)", lambda k: (half(k),) * 2), ("BASELINE no borders, only insertions", lambda k: M.nothing({"new": 1.}, k))): row(n, "baseline", "", False, np.array([marks(traces()[k], *f_(k)) for k in ks]), N[n], False)
    for r_ in rows: r_["score"] = (r_["A"] + r_["B"]) / 2
    rows.sort(key=lambda q: -q["score"]); place = 0
    for q in rows:
        if q["place"]: place += 1; q["place"] = place
        else: q["place"] = 0
    pickle.dump(rows, open(os.path.join(CACHE2, "rows.pkl"), "wb"))
    for q in rows:
        if q["place"] <= 30 or q["place"] > place - 5: print(f"{q['place'] or '  -':>3} {q['score']:.3f}  old {q['A']:.3f}  new {q['B']:.3f}  {q['name']} [{q['kind']}{', taught' if q['taught'] else ''}]")
    print(place, "ranked")
