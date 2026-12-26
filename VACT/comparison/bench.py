"""The test bench: the same sessions, the same contact, the same score for every method.

sessions   5 recordings with layers marked by hand            (kind "real")
           40 sessions glued from the marked layers, 4 for every pair of recordings ("glued")
           11 recordings where only the ORDER of the layers is known, from the folder name
           the public demo: 8 insertions, zucchini or chicken
trace      what VA's front end hands to every method: contact, gated band levels, weights, pops
"""
import os, sys, pickle, itertools, glob
for _n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
VA = os.environ.get("VA_DIR", os.path.join(HERE, "..", "va2", "VA"))
DATA = os.environ.get("VA_DATA", os.path.join(HERE, "..", "data", "VA"))
CACHE = os.path.join(HERE, "cache")
sys.path.insert(0, VA)
import numpy as np
from typing import NamedTuple
import config as cfg
from label_score import compare
from labels import labels_of
from offline import listen, frame_noise, LATE, Heard
from replay import load_recording
from tissue_tracker import TissueTracker, QUIET
from usb_needle import Piece

RATE, HOP = cfg.SAMPLE_RATE, 400
REAL = ["foam & sponge", "rubber & sponge", "rubber & foam", "rubber foam and sponge (denoiser)",
        "rubber two layers of thin cardboard then foam then sponge (denoiser)"]
SHORT = ["Foam, sponge", "Rubber, sponge", "Rubber, foam", "Rubber, foam, sponge",
         "Rubber, cardboard, foam, sponge"]
MATERIAL = [["foam", "sponge"], ["rubber", "sponge"], ["rubber", "foam"],
            ["rubber", "foam", "sponge"], ["rubber", "cardboard", "foam", "sponge"]]
# order of the layers, from the names of the folders. The names in "new data" are shortened
# translations; the original (Arabic) names in new data.zip are more complete and used here
ORDER = {
 "v/one layer of orange  peel and rubber without": "PR",
 "v/two layers of orange  peel and rubber without": "PR",
 "v/two layers of rubberr": "R",
 "v/thin cardboad in between of two layers of rubber insertion and extortion": "RCR",
 "v/thin cardboard in between of two layers of orange peel and a rubber in the end": "PCPR",
 "v/orange peel then rubber then cardboard then rubber (and a contact with paper at the very end)": "PRCR",
 "v/rubber and two layers of orange peel between two layers of thin cardboard then rubber": "RCPCR",
 "new data/2 paper with orange inbetween": "CPCFS",
 "new data/foam, rubber, sponge": "RFS",
 "new data/paper, foam, sponge": "CRFS",
 "new data/sponge,foam , in and out": "FS",
}

TOUCHES = [3.16, 2.05, 1.93, 3.55, 1.85]      # first moment of real contact (force, sound)

class Session(NamedTuple):
    name: str
    kind: str
    recs: tuple          # which marked recordings are in it
    piece: Piece
    parts: list          # [(material, start, end)] in seconds, or None
    order: str           # or None

def _slice(p, a, b):
    a, b = int(a * RATE), int(b * RATE)
    return [p.signal[a:b].astype(float), p.cut[a:b], p.slow[a:b].astype(float)]

def _glue(pieces):
    """Join pieces: 5 ms cross-fade for the sound; the slow part goes on where it was and then
    forgets the step like the amplifier does (FORCE_FORGETS_SEC)."""
    sig, cut, slow = pieces[0]
    n = int(.005 * RATE); fade = np.linspace(0, 1, n)
    for s, c, f in pieces[1:]:
        s, f = s.copy(), f.copy()
        s[:n] = s[:n] * fade + sig[-n:][::-1] * (1 - fade)
        f += (slow[-200:].mean() - f[:200].mean()) * np.exp(-np.arange(f.size) / RATE / cfg.FORCE_FORGETS_SEC)
        sig, cut, slow = np.r_[sig, s], np.r_[cut, c], np.r_[slow, f]
    return Piece(sig.astype(np.float32), cut=cut, slow=slow.astype(np.float32))

def build_sessions():
    out, rec, parts = [], [], []
    for i, name in enumerate(REAL):
        path = os.path.join(DATA, "new data2", name, "raw_adc.npy")
        p = load_recording(path)
        lab = [(m, a / RATE, b / RATE) for (k, a, b), m in zip(labels_of(path), MATERIAL[i])]
        assert len(lab) == len(MATERIAL[i])
        rec.append(p); parts.append(lab)
        out.append(Session(SHORT[i], "real", (i,), p, lab, None))
    dice = np.random.RandomState(2024)
    for i, j in itertools.combinations(range(5), 2):
        # a label can begin before the needle really touches (recording 1: 0.8 s earlier)
        layers = [(m, r, max(a, TOUCHES[r]), b) for r in (i, j) for m, a, b in parts[r]]
        for k in range(4):
            air = {r: _slice(rec[r], .1, min(parts[r][0][1], TOUCHES[r]) - .15) for r in (i, j)}
            pieces, truth, t = [], [], 0.0
            for visit in range(2):
                n, chain = dice.randint(2, 4), []
                for tries in range(200):
                    chain = [layers[q] for q in dice.permutation(len(layers))[:n]]
                    if all(a[0] != b[0] for a, b in zip(chain, chain[1:])) and \
                            {c[1] for c in chain} == {i, j}: break
                pieces.append(air[chain[0][1]]); t += pieces[-1][0].size / RATE     # its own air
                for m, r, a, b in chain:
                    pieces.append(_slice(rec[r], a, b)); d = pieces[-1][0].size / RATE
                    truth.append((m, t, t + d)); t += d
            pieces.append(air[chain[-1][1]])
            out.append(Session(f"glued {i}{j}{k}", "glued", (i, j), _glue(pieces), truth, None))
    for name, order in ORDER.items():
        out.append(Session(name, "order", (), load_recording(os.path.join(DATA, name, "raw_adc.npy")), None, order))
    out.append(Session("demo", "demo", (), load_recording(os.path.join(VA, "demo", "needle_demo.wav")), None, "ZCZZZCCC"))
    return out

class Trace:
    """Everything the front end of VA (without its own layers) says about one session."""

def make_trace(s):
    h = listen(s.piece)
    n = len(h.levels)
    va = TissueTracker(frame_noise())
    tr = Trace()
    tr.name, tr.kind, tr.recs, tr.parts, tr.order, tr.n = s.name, s.kind, s.recs, s.parts, s.order, n
    tr.heard = h
    tr.G = np.zeros((n, 26)); tr.w = np.zeros(n); tr.L = h.levels
    tr.visit = np.zeros(n, int); tr.first = np.zeros(n, int); tr.ended = np.zeros(n, int)
    tr.touch = np.zeros(n, bool); tr.leaving = np.zeros(n, bool); tr.live_contact = np.zeros(n, bool)
    tr.quiet = h.levels.astype(float).copy()                  # what counted as quiet at that moment
    tr.va_live = np.zeros(n, int); tr.force = np.zeros(n); tr.machine = np.full(n, -1)
    for t in range(n):
        slow = h.slow[t]
        va.step(h.levels[t], bool(h.lost[t]), None if np.isnan(slow) else slow)
        if va.newest is not None:
            tr.G[t], tr.w[t] = va.newest[0], max(va.newest[1], 1e-3)
        if va.ready: tr.quiet[t] = va._quiet
        now = va.insertion
        if now is not None: tr.visit[t], tr.first[t] = now
        tr.ended[t] = va.ended; tr.leaving[t] = va._leaving; tr.touch[t] = va.in_contact
        tr.force[t] = va._force.force * (va._force._sign or 1)
        if va.machine_since is not None: tr.machine[t] = va.machine_since; va.machine_since = None
        if t >= LATE:
            tr.va_live[t - LATE] = max(va.labels[t - LATE], 0)
    lab = np.maximum(va.labels[:n].astype(int), 0)
    tr.va_live[n - LATE:] = lab[n - LATE:]
    tr.va_end = lab
    tr.contact_live, tr.contact = tr.va_live > 0, lab > 0
    tr.pop = va._pops.proof[:n + 8].astype(float).copy(); tr.loud = va._pops.loud[:n].astype(float).copy()
    tr.pushed = np.r_[va._pushed, np.ones(n, bool)][:n].copy()
    return tr

def score(tr, end, live):
    a, b = compare(tr.parts, end, tr.heard.times), compare(tr.parts, live, tr.heard.times)
    return dict(end=a.right, live=b.right, found=a.found, borders=a.borders, false=a.false)

def order_score(tr, end):
    """How well does the order of the numbers fit the order of the materials? 1 - (smallest
    number of layers to insert, delete or change) / (layers), while the needle goes in."""
    out = []
    visits = [v for v in np.unique(tr.visit) if v > 0]
    for v in visits:
        at = np.flatnonzero((tr.visit == v) & tr.contact)
        if at.size < 80: continue
        stop = np.flatnonzero((tr.visit == v) & tr.leaving)
        last = at[-1] + 1
        if stop.size:                       # the force has fallen: its maximum is the end
            seg = np.arange(at[0], stop[0] + 1); last = seg[np.argmax(tr.force[seg])] + 1
        lab = end[at[0]:last]; lab = lab[lab > 0]
        if lab.size == 0: out.append(0.0); continue
        cuts = np.flatnonzero(np.diff(lab)) + 1
        seq = [int(lab[a]) for a, b in zip(np.r_[0, cuts], np.r_[cuts, lab.size]) if b - a >= 10]
        seq = [a for k, a in enumerate(seq) if k == 0 or a != seq[k - 1]]
        out.append(max(0.0, 1 - best_edit(seq, tr.order) / max(len(tr.order), 1)))
        if tr.name.endswith("in and out"): continue
        break                                # the other recordings go in once
    return float(np.mean(out)) if out else 0.0

def best_edit(seq, order):
    """Edit distance under the best one-to-one renaming of the numbers."""
    ids = sorted(set(seq)); mats = sorted(set(order))
    seq = seq[:14]; best = 99
    pool = mats + ["x%d" % i for i in range(len(ids))]
    if len(ids) > 5: ids = ids[:5]
    for perm in itertools.permutations(pool, len(ids)):
        m = dict(zip(ids, perm)); s = [m.get(a, "?") for a in seq]
        d = list(range(len(order) + 1))
        for i, a in enumerate(s, 1):
            prev, d[0] = d[0], i
            for j, b in enumerate(order, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
        best = min(best, d[-1])
    return best

def demo_score(tr, end):
    """8 insertions, zucchini or chicken: share of insertions with the right number."""
    from scipy.optimize import linear_sum_assignment
    runs = np.flatnonzero(np.diff(np.r_[0, tr.contact.astype(int), 0])).reshape(-1, 2)
    runs = [r for r in runs if r[1] - r[0] >= 20]
    lab = [np.bincount(np.maximum(end[a:b], 0)).argmax() for a, b in runs]
    if len(runs) != 8: return np.nan
    t = np.zeros((2, max(lab) + 1))
    for m, l in zip(tr.order, lab): t["ZC".index(m), l] += 1
    t = t[:, 1:] if t.shape[1] > 1 else t * 0
    i, j = linear_sum_assignment(-t)
    return float(t[i, j].sum() / 8)

_cache = None
def traces():
    global _cache
    if _cache is None:
        with open(os.path.join(CACHE, "traces.pkl"), "rb") as f: _cache = pickle.load(f)
    return _cache

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import bench
    ss = bench.build_sessions()
    with ProcessPoolExecutor(4) as pool: tt = list(pool.map(bench.make_trace, ss))
    with open(os.path.join(CACHE, "traces.pkl"), "wb") as f: pickle.dump(tt, f)
    with open(os.path.join(CACHE, "sessions.pkl"), "wb") as f: pickle.dump(ss, f)
    for k in ("real", "glued"):
        r = [score(t, t.va_end, t.va_live) for t in tt if t.kind == k]
        print(k, len(r), {q: round(float(np.mean([a[q] for a in r])), 3) for q in r[0]})
    print("order", [(t.order, round(order_score(t, t.va_end), 2), t.visit.max()) for t in tt if t.kind == "order"])
    print("demo", demo_score(tt[-1], tt[-1].va_end), "machine", [t.name for t in tt if (t.machine >= 0).any()])
    print("frames in contact", sum(int((t.visit > 0).sum()) for t in tt), "of", sum(t.n for t in tt))
