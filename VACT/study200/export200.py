"""ranking_200.csv, live_labels.npz, the numbers for the report"""
from registry import *
import csv
from rank200 import boot_old
TEXT_ = {"ADWIN": "border when the averages of two parts of a growing window differ too much", "KSWIN": "border when a Kolmogorov-Smirnov test finds the newest values different", "HDDM (averages)": "border when averages drift apart more than Hoeffding's bound allows", "HDDM (weighted)": "the same with weighted averages: new values count more", "DDM": "border when the error rate of a small predictor rises", "EDDM": "border when the distance between errors gets shorter", "FHDDM": "border when the share of right predictions falls below its best by more than Hoeffding's bound", "RDDM": "DDM that forgets old errors", "ECDD": "moving average of the errors, with a limit", "STEPD": "error rate now against error rate before (test of proportions)", "One-class SVM": "a border around the sound of the layer; many moments outside = new layer", "Online LODA": "random one-dimensional histograms: is this sound rare?", "xStream": "random half-space chains: is this sound rare?", "RS-Hash": "random hashing: is this sound rare?", "Robust random cut forest": "random trees: how far off is this sound?", "Half-space trees": "random trees of half-spaces: is this sound rare?", "Autoencoder": "a small network learns to copy the sound of the layer; copies get bad = new layer", "Distance to neighbours": "distance to the nearest sounds of the layer", "Energy distance": "energy distance between the newest sounds and the layer", "Wasserstein distance": "how much must be moved to turn the layer's sounds into the newest ones?", "Density ratio (classifier)": "can a classifier tell the newest sounds from the layer?", "Bhattacharyya distance": "overlap of two Gauss curves: newest sounds and layer", "CUSUM of squares": "sum of squared surprises runs away from a straight line"}
def places(rows, recs, real, rounds=3000):
    """places when the recordings are drawn again and again: 90 % of the draws are between low and high; how often is it first?"""
    r = np.random.RandomState(0); H = np.array([q["H"][:, 0] for q in rows]); E = np.array([q["each"] for q in rows]); out = []
    for _ in range(rounds):
        c = np.bincount(r.randint(0, 5, 5), minlength=5); w = np.array([np.prod([c[a] for a in q]) for q in recs], float)
        if (w * real).sum() == 0 or (w * ~real).sum() == 0: continue
        s = (H * w * real).sum(1) / (w * real).sum() / 2 + (H * w * ~real).sum(1) / (w * ~real).sum() / 2 + E[:, r.randint(0, E.shape[1], E.shape[1])].mean(1); out.append((-s).argsort().argsort() + 1)
    out = np.array(out); return np.percentile(out, 5, axis=0), np.percentile(out, 95, axis=0), (out == 1).mean(0)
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
    import blind, vact2; KS = blind.start(pkl); vact2.prepare_sounds(KS); vact2_named = []
    for k in KS: e, l = vact2.vact2(k); vact2_named.append(vact2.K.named(vact2._s[k][0], vact2.lesson_of(k).model.names, l) if vact2.lesson_of(k).trusted else np.nan)
    best = top[0]; ba, bb = boot_old(best["H"], recs, real), interval(best["each"])
    for r in rows:
        a, b = boot_old(r["H"], recs, real), interval(r["each"]); s_ = (a[:min(len(a), len(b))] + b[:min(len(a), len(b))]) / 2; t_ = (ba[:len(s_)] + bb[:len(s_)]) / 2; r["low"], r["high"] = np.percentile(s_, [5, 95]); r["beaten"] = float((s_ >= t_ - 1e-12).mean())
        r["named"] = np.mean(vact2_named) if r["name"] == "VACT 2" else np.mean([named(t.parts, t.heard.times[:t.n], q[1], q[3]) for t, q in zip(new, r["new"])]) if r["taught"] and all(q[3] for q in r["new"]) else np.nan
    for r, *p in zip(top, *places(top, recs, real)): r["p"] = p
    with open(os.path.join(OUTDIR, "ranking_200.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["place", "method", "kind", "needs_marked_examples", "score_percent", "old_live_percent", "new_live_percent", "place_from_90", "place_to_90", "first_in_percent_of_draws", "new_right_by_name_percent", "new_at_the_end_percent", "new_share_of_time_percent", "ms_per_10ms_frame", "source_of_the_code", "what_it_does"])
        for r in top:
            v = P.get(r["name"], {}); text = v.get("text") or TEXT_.get(r["name"]) or {"VACT 2": "VACT with a library of taught tissues and a self-test"}.get(r["name"], ""); ms = online.get(r["name"], (0, np.nan))[1]
            w.writerow([r["place"], r["name"], r["kind"], "yes" if r["taught"] else "no", *[f"{100 * r[a]:.6f}" for a in ("score", "A", "B")], f"{r['p'][0]:.0f}", f"{r['p'][1]:.0f}", f"{100 * r['p'][2]:.1f}", "" if np.isnan(r["named"]) else f"{100 * r['named']:.1f}", f"{100 * r['B_end']:.1f}", f"{100 * r['B_time']:.1f}", "" if np.isnan(ms) else f"{ms:.3f}", r["source"], text])
    Z = {"methods": np.array([r["name"] for r in top]), "recordings": np.array([t.name for t in new])}
    for i, t in enumerate(new): Z[f"times_{i}"] = t.heard.times[:t.n]; Z[f"labels_{i}"] = np.array([r["new"][i][1] for r in top], np.int8)
    np.savez_compressed(os.path.join(OUTDIR, "live_labels.npz"), **Z); pickle.dump(rows, open(os.path.join(CACHE2, "rows.pkl"), "wb")); print("written", len(top))
