import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from confirm_look import *
one = {}; m1, m3 = ~new_rule & tex, new_rule & tex; r = np.random.RandomState(0)
for kind in ("old", "all"):
    a, b = nested(S[m1], kind)[2], nested(S[m3], kind)[2]; one[kind] = a, b
    print(kind, "per recording: before", np.round(a[group != 1], 2), "\n    with confirmation  ", np.round(b[group != 1], 2)); d = b - a; print("    difference on the new recordings: mean %.3f, better in %d, worse in %d of 8" % (d[group == 2].mean(), (d[group == 2] > .01).sum(), (d[group == 2] < -.01).sum()))
    z = [];                                       # recordings drawn again
    for _ in range(4000):
        c = np.bincount(r.randint(0, 5, 5), minlength=5); w = np.array([np.prod([c[x] if x < 5 else 1 for x in q]) for q in recs], float); g0, g1 = w * (group == 0), w * (group == 1)
        if g0.sum() and g1.sum(): z.append((g0 @ d / g0.sum() + g1 @ d / g1.sum()) / 4 + d[group == 2][r.randint(0, 8, 8)].mean() / 2)
    print("    total difference %.3f, 90 %% range %.3f to %.3f" % (((d[group == 0].mean() + d[group == 1].mean()) / 2 + d[group == 2].mean()) / 2, *np.percentile(z, [5, 95])))
j = np.flatnonzero(m3)[np.argmax(C_[m3])]; print("chosen setting (all 13 recordings):", R1[j][0], R1[j][1]); print("best with the answers, number of settings tried in all:", len(S) + 1600)
print("best setting for EVERY recording separately, with the answers:", np.round(S.max(0)[group != 1], 2), round(float(((S.max(0)[group == 0].mean() + S.max(0)[group == 1].mean()) / 2 + S.max(0)[group == 2].mean()) / 2), 3))
