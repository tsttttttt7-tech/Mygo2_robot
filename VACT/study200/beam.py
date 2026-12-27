"""VACT 3: one probability model, computed online with a bounded beam of explanations. No marks are used.
 Tissue c has a typical sound mu_c (unknown, prior: any sound). A layer of it sounds a little different: m = mu_c + N(0, vary*B). Inside a layer the sound drifts slowly
 (Kalman filter, variance drift*B per second). A frame is m + noise (R), and counts `evidence` x its loudness weight.
 A border has the chance 1/length per frame, more after a pop, none before the layer is `shortest` old. Behind it: a new tissue (alpha) or a known one.
 Every explanation = (borders, tissue numbers). The best `BEAM` are kept. Shown at t: the tissue of frame t-12 in the most probable explanation."""
import numpy as np, numba as nb, math
MOST = 8
@nb.njit(cache=True, fastmath=True)
def follow(X, w, pop, visit, contact, R, B, evidence, vary, drift, length, popgain, poplevel, shortest, alpha, lag, BEAM, again):
    n, d = X.shape; out = np.zeros(n, nb.int64); Q = drift * B / 100.; V = vary * B; M_ = MOST
    S = np.zeros(BEAM); m = np.zeros((BEAM, d)); P = np.zeros((BEAM, d)); c = np.zeros(BEAM, nb.int64); r = np.zeros(BEAM, nb.int64); k = np.zeros(BEAM, nb.int64); mu = np.zeros((BEAM, M_, d)); W = np.zeros((BEAM, M_, d)); H = np.zeros((BEAM, lag + 1), nb.int64); cnt = np.zeros((BEAM, M_))
    S2, m2, P2, c2, r2, k2, mu2, W2, H2, cnt2 = S.copy(), m.copy(), P.copy(), c.copy(), r.copy(), k.copy(), mu.copy(), W.copy(), H.copy(), cnt.copy()
    alive = 1; seen = 0; recent = 0.; for_all = -1; h0 = math.log(1. / length)
    CS = np.zeros(BEAM * (M_ + 2)); CI = np.zeros(BEAM * (M_ + 2), nb.int64); CC = np.zeros(BEAM * (M_ + 2), nb.int64)
    for t in range(n):
        if visit[t] == 0:
            seen = 0; H[:, :] = 0; continue
        begin = seen == 0; seen += 1; recent = max(recent * .85, pop[t] if pop[t] < 50 else 50.); hint = popgain * max(0., min(recent / poplevel, 2.) - .5) if recent > .5 * poplevel else 0.
        # 1 which explanations are possible now
        q = 0; hb = min(h0 + hint, -.05); hs = math.log(1 - math.exp(hb))
        for i in range(alive):
            can = begin or r[i] >= shortest
            if not begin: CS[q] = S[i] + (hs if can else 0.); CI[q] = i; CC[q] = c[i]; q += 1
            if can and (begin or t % 2 == 0):
                tot = alpha
                for j in range(k[i]): tot += cnt[i, j]
                f = 0. if begin else hb + math.log(2.)
                for j in range(k[i]):
                    if begin or j != c[i]: CS[q] = S[i] + f + math.log(cnt[i, j] / tot) - again; CI[q] = i; CC[q] = j; q += 1
                if k[i] < M_: CS[q] = S[i] + f + math.log(alpha / tot); CI[q] = i; CC[q] = k[i]; q += 1
        # 2 how well does each expect the new sound
        e = evidence * w[t]
        if e > 0:
            for a in range(q):
                i = CI[a]; j = CC[a]; stay = (not begin) and j == c[i]; l = 0.
                for g in range(d):
                    if stay: pm = m[i, g]; pv = P[i, g] + Q[g]
                    elif j < k[i]: pm = mu[i, j, g]; pv = W[i, j, g] + V[g]
                    else: pm = 0.; pv = B[g] + V[g]
                    v = pv + R[g] / e; z = X[t, g] - pm; l -= .5 * (z * z / v + math.log(v * e / R[g]))
                CS[a] += l
        # 3 the best stay
        o = np.argsort(-CS[:q]); top = CS[o[0]]; new = 0
        for a_ in range(q):
            a = o[a_]
            if new >= BEAM or CS[a] < top - 30: break
            i = CI[a]; j = CC[a]; stay = (not begin) and j == c[i]; dup = False
            for b in range(new):                                # same tissue, border at nearly the same moment: one explanation is enough
                if c2[b] == j and k2[b] == max(k[i], j + 1) and abs(r2[b] - (r[i] + 1 if stay else 1)) <= 3 and H2[b, 0] == H[i, 1 if lag > 0 else 0]:
                    same = True
                    for g in range(min(3, d)):
                        if abs(m2[b, g] - m[i, g]) > .05: same = False
                    if same: dup = True; break
            if dup: continue
            b = new; new += 1; S2[b] = CS[a] - top; c2[b] = j; k2[b] = max(k[i], j + 1); r2[b] = r[i] + 1 if stay else 1; mu2[b] = mu[i]; W2[b] = W[i]; cnt2[b] = cnt[i]; H2[b, :-1] = H[i, 1:]; H2[b, -1] = j + 1
            if stay:
                for g in range(d): m2[b, g] = m[i, g]; P2[b, g] = P[i, g] + Q[g]
            else:
                if r[i] > 0 and k[i] > 0:                       # the finished layer teaches its tissue
                    h = c[i]
                    for g in range(d):
                        pv = P[i, g] + V[g]; K = W2[b, h, g] / (W2[b, h, g] + pv); mu2[b, h, g] += K * (m[i, g] - mu2[b, h, g]); W2[b, h, g] *= 1 - K
                for g in range(d):
                    if j >= k[i]: mu2[b, j, g] = 0.; W2[b, j, g] = B[g]
                    m2[b, g] = mu2[b, j, g]; P2[b, g] = W2[b, j, g] + V[g]
                cnt2[b, j] += 1
            if e > 0:
                for g in range(d): K = P2[b, g] / (P2[b, g] + R[g] / e); m2[b, g] += K * (X[t, g] - m2[b, g]); P2[b, g] *= 1 - K
        S, S2 = S2, S; m, m2 = m2, m; P, P2 = P2, P; c, c2 = c2, c; r, r2 = r2, r; k, k2 = k2, k; mu, mu2 = mu2, mu; W, W2 = W2, W; H, H2 = H2, H; cnt, cnt2 = cnt2, cnt; alive = new
        if t >= lag and contact[t - lag]:
            v = np.zeros(M_ + 1)
            for b in range(alive): v[H[b, 0]] += math.exp(S[b])
            out[t - lag] = v[1:].argmax() + 1 if v[1:].max() > 0 else 1
    return out
SPACE = {"evidence": (.15, .02, 1.), "vary": (.15, .01, .8), "drift": (.05, .002, 1.), "length": (300., 60., 3000.), "popgain": (3., .5, 9.), "poplevel": (2.5, 1., 6.), "shortest": (30, 10, 70), "alpha": (2., .1, 40.), "again": (.5, 0., 4.)}
def run(tr, X, noise, between, q, lag=12, beam=48):
    n = tr.n; return follow(np.ascontiguousarray(X[:n], dtype=float), np.asarray(tr.w[:n], float), np.asarray(tr.pop[:n], float), np.asarray(tr.visit[:n], np.int64), np.asarray(tr.contact_live[:n], bool), np.asarray(noise, float) + 1e-9, np.asarray(between, float) + 1e-9, q["evidence"], q["vary"], q["drift"], q["length"], q["popgain"], q["poplevel"], int(q["shortest"]), q["alpha"], lag, beam, q["again"])
