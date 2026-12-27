"""ranking_200.csv, live_labels.npz, the numbers for the report"""
from registry import *
import csv
from rank200 import boot_old
OUTDIR = os.path.join(HOME, "..", "out2")
def interval(v, seed=0, rounds=4000):
    r = np.random.RandomState(seed); return np.array([v[r.randint(0, len(v), len(v))].mean() for _ in range(rounds)])
def named(rec_parts, times, lab, names):
    """share right BY NAME, every layer counts the same (taught methods only)"""
    y = {}; out = []
    for m in sorted({p[0] for p in rec_parts}):
        at = np.zeros(len(times), bool)
        for q, a, b in rec_parts:
            if q == m: at |= (times >= a + EDGE) & (times < b - EDGE)
        out.append(np.mean([names.get(int(v)) == m for v in lab[at]]) if at.any() else np.nan)
    return float(np.nanmean(out))
if __name__ == "__main__":
    pkl = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CACHE2, "new.pkl"); load(); rows = pickle.load(open(os.path.join(CACHE2, "rows.pkl"), "rb")); new = [q[0] for q in pickle.load(open(pkl, "rb"))]; new = [t for t in new if t.parts]
    ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; recs = [traces()[k].recs for k in ks]; real = np.array([traces()[k].kind == "real" for k in ks]); online = pickle.load(open(os.path.join(CACHE2, "online.pkl"), "rb")); top = [r for r in rows if 0 < r["place"] <= 200]
    best = top[0]; ba, bb = boot_old(best["H"], recs, real), interval(best["each"])
    for r in rows:
        a, b = boot_old(r["H"], recs, real), interval(r["each"]); s_ = (a[:min(len(a), len(b))] + b[:min(len(a), len(b))]) / 2; t_ = (ba[:len(s_)] + bb[:len(s_)]) / 2; r["low"], r["high"] = np.percentile(s_, [5, 95]); r["beaten"] = float((s_ >= t_ - 1e-12).mean())
        r["named"] = np.mean([named(t.parts, t.heard.times[:t.n], q[1], q[3]) for t, q in zip(new, r["new"])]) if r["taught"] and all(q[3] for q in r["new"]) else np.nan
    with open(os.path.join(OUTDIR, "ranking_200.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["place", "method", "kind", "needs_marked_examples", "score_percent", "old_live_percent", "new_live_percent", "low_90", "high_90", "as_good_as_place_1_in_percent_of_draws", "new_right_by_name_percent", "new_at_the_end_percent", "new_share_of_time_percent", "ms_per_10ms_frame", "source_of_the_code", "what_it_does"])
        for r in top:
            v = P.get(r["name"], {}); text = v.get("text") or {"VACT 2": "VACT with a library of taught tissues and a self-test"}.get(r["name"], ""); ms = online.get(r["name"], (0, np.nan))[1]
            w.writerow([r["place"], r["name"], r["kind"], "yes" if r["taught"] else "no", *[f"{100 * r[a]:.4f}" for a in ("score", "A", "B")], f"{100 * r['low']:.1f}", f"{100 * r['high']:.1f}", f"{100 * r['beaten']:.0f}", "" if np.isnan(r["named"]) else f"{100 * r['named']:.1f}", f"{100 * r['B_end']:.1f}", f"{100 * r['B_time']:.1f}", "" if np.isnan(ms) else f"{ms:.3f}", r["source"], text])
    Z = {"methods": np.array([r["name"] for r in top]), "recordings": np.array([t.name for t in new])}
    for i, t in enumerate(new): Z[f"times_{i}"] = t.heard.times[:t.n]; Z[f"labels_{i}"] = np.array([r["new"][i][1] for r in top], np.int8)
    np.savez_compressed(os.path.join(OUTDIR, "live_labels.npz"), **Z); pickle.dump(rows, open(os.path.join(CACHE2, "rows.pkl"), "wb")); print("written", len(top))
