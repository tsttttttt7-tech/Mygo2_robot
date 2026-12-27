from beam_search import *; import glob
R1 = [r for p in sorted(glob.glob(os.path.join(CACHE2, "confirm_*_*.pkl"))) for r in pickle.load(open(p, "rb"))]; S = np.array([r[2] for r in R1]); new_rule = np.array(["confirm" in r[1] for r in R1]); tex = np.array([tuple(r[1]["sounds"]) == ("texture",) for r in R1])
A = (S[:, group == 0].mean(1) + S[:, group == 1].mean(1)) / 2; B = S[:, group == 2].mean(1); C_ = (A + B) / 2
for name, m in (("old VACT rule, texture only", ~new_rule & tex), ("old VACT rule, all", ~new_rule), ("confirmation, texture only", new_rule & tex), ("confirmation, all", new_rule), ("everything", new_rule | True)):
    print(f"--- {name}: {m.sum()} settings; middle setting {np.median(C_[m]):.3f}, best 10 % {np.quantile(C_[m], .9):.3f}, maximum with the answers {C_[m].max():.3f}")
    for kind in ("old", "all"):
        o = [nested(S[m], kind, top) for top in (1, 5, 20)]; print(f"   held out, {kind}: " + "  ".join(f"best {n}: {a:.3f}/{b:.3f} = {(a + b) / 2:.3f}" for n, (a, b, s, p) in zip((1, 5, 20), o)))
for j in np.argsort(-C_)[:6]: print(round(float(A[j]), 3), round(float(B[j]), 3), {a: (round(b, 2) if isinstance(b, float) else b) for a, b in R1[j][1].items()}, np.round(S[j][group != 1], 2))
m = new_rule; from scipy.stats import spearmanr
for a in ("confirm", "wait", "sure", "after", "pop", "limit", "votes", "shortest", "again", "scale"): print(a, round(float(spearmanr([r[1][a] for r, x in zip(R1, m) if x], C_[m])[0]), 2), end="; ")
print()
