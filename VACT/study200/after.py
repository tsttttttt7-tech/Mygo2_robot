"""After the blind test: what is behind the numbers?"""
import blind; from blind import *; from scipy.stats import spearmanr
KS = start(os.path.join(CACHE2, "new.pkl")); import vact2; vact2.prepare_sounds(list(range(57, len(traces())))); tt = traces(); K = vact2.K
rows = pickle.load(open(os.path.join(CACHE2, "rows.pkl"), "rb")); allr = [r for r in rows if r["place"]]; A = np.array([r["A"] for r in allr]); B = np.array([r["B"] for r in allr]); print("all %d methods: rank correlation old-new %.2f (p=%.3f)" % (len(A), *spearmanr(A, B)))
for name, ok in (("without examples", lambda r: not r["taught"] and r["kind"] != "hybrid"), ("taught classifiers", lambda r: r["kind"] == "taught classifier"), ("hybrids", lambda r: r["kind"] == "hybrid")): q = np.array([ok(r) for r in allr]); print(f"  {name}: {q.sum()}, corr {spearmanr(A[q], B[q])[0]:.2f}, mean old {A[q].mean():.3f} new {B[q].mean():.3f}")
E = np.array([r["each"] for r in allr]); h = [spearmanr(E[:, list(c)].mean(1), E[:, [i for i in range(8) if i not in c]].mean(1))[0] for c in __import__("itertools").combinations(range(8), 4)]; print("new: 4 recordings against the other 4, rank correlation %.2f (%.2f to %.2f)" % (np.mean(h), min(h), max(h)))
nm = []; print("VACT 2, by name:")
for k in KS:
    t = vact2.lesson_of(k); e, l, = vact2.vact2(k); s = vact2._s[k][0]; v = K.named(s, t.model.names, l); nm.append(v); y, names = truth(tt[k]); print(f"  {tt[k].name:20s} trusted {t.trusted} self-test {t.names_right:.2f} / {t.sorted_right:.2f}, {t.model.settings['sound']:8s} by name {v:.2f}", {m: {(t.model.names + ['new', '-'])[int(i) - 1]: round(float((l[y == q + 1] == i).mean()), 2) for i in np.unique(l[y == q + 1])} for q, m in enumerate(names)}, "loudness", [round(float(np.median(tt[k].L[y == q + 1].mean(1))), 1) for q in range(2)], "force", [round(float(np.nanmedian(np.abs(tt[k].force[y == q + 1]))), 2) for q in range(2)])
print("average by name %.3f" % np.mean(nm))
u = [k for k in range(57, len(tt)) if not tt[k].parts]; model = K.teach([vact2._s[k][0] for k in KS], [vact2._s[k][1] for k in KS])
for k in u:
    e, l = K.follow(model.model, vact2._s[k][0]); a = vact2._s[k][1]; f_ = lambda z: [(int(z[i]), round(i / 100, 1)) for i in np.r_[0, np.flatnonzero(np.diff(z)) + 1]]; print(tt[k].name, "VACT without marks:", f_(a)); print("   taught apple+squishy:", [((model.model.names + ["new"])[v - 1] if v else "-", w) for v, w in f_(l)]); print("   VA:", f_(tt[k].va_live))
