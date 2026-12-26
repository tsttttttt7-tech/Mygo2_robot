"""All methods: 39 + 3 combinations of the first figure, and the 50 new ones. A method is
(name, group, make(settings, session number) -> (labels at the end, labels live), settings)."""
from drive import *
import finders as f, streams as s, features as ft, online as o
from extended import MoreTracker, run_tracker
from picture_features import LATE as PIC_LATE
F = X = T = None
def load():
    global F, T, ACF, X
    if F is None:
        F = pickle.load(open(os.path.join(CACHE, "features.pkl"), "rb")); T = pickle.load(open(os.path.join(CACHE, "tables.pkl"), "rb"))
        z = np.load(os.path.join(VA, "picture_tables.npz")); T["rocket"] = dict(noise=z["rocket_noise"], between=z["rocket_between"], to=np.eye(7), mu=np.zeros(7))
        T["va"] = dict(noise=VA_NOISE, between=VA_BETWEEN)
        X = {n: [((F[k][n] - T[n]["mu"]) @ T[n]["to"]) for k in range(len(F))] for n in F[0]}
        X["va"] = [t.G @ VA_DIRECTIONS for t in traces()]
        a, b = T["va"], T["rocket"]; k = .8
        T["both"] = dict(noise=np.r_[a["noise"], k * k * b["noise"]], between=np.r_[a["between"], k * k * b["between"]])
        X["both"] = [np.hstack([np.r_[np.repeat(p[:1], 8, 0), p[:-8]], k * q]) for p, q in zip(X["va"], X["rocket"])]      # both 8 frames late
        ACF = pickle.load(open(os.path.join(CACHE, "acf.pkl"), "rb"))
        X["picture"] = [ft.picture(t) for t in traces()]
log, lin, whole = "log", "lin", "whole"
LAYER = dict(new=(1., .3, 3., log), shortest=(40, 20, 80, whole), again=(20., 5., 60., log), pop=(2.5, 1., 6., log))
def layers(tr, finder, feat, q, k, late=0, scale=1.):
    t = T[feat]; no, be = t["noise"] * scale ** 2, t["between"] * scale ** 2
    m = Layers(finder(no, be), no, be, q["new"], int(q["shortest"]), q["again"], q.get("pop", 99.), MOST, LEAST, MATCH)
    return follow(tr, m, X[feat][k] * scale, late)
def looking(ask, space, every=3, longest=350, alt=None):
    names = list(space)
    def make(q, k):
        tr = traces()[k]
        def finder(no, be):
            z = f.Look(ask, no, be, [q[n] for n in names], every, longest)
            if alt: z.alt = alt(k)
            return z
        return layers(tr, finder, "va", q, k)
    return make, {**space, **LAYER}
def own(cls, space, alt=None, feat="va"):
    names = list(space)
    def make(q, k):
        def finder(no, be):
            z = cls(no, be, [q[n] for n in names])
            if alt: z.alt = alt(k)
            return z
        return layers(traces()[k], finder, feat, q, k)
    return make, {**space, **LAYER}
CUSUM = dict(limit=(1.2, .3, 3., log), votes=(25., 5., 80., log), smooth=(35, 12, 70, whole))
def cusum(feat):
    late = 8 if feat in ("rocket", "both") else 1 if feat == "lbp" else 0
    def make(q, k): return layers(traces()[k], lambda no, be: Cusum(no, q["limit"], q["votes"], q["smooth"]), feat, q, k, late, q["scale"])
    return make, {**CUSUM, "scale": (1.2, .6, 4., log), **LAYER}
def regions(how, last):
    def make(q, k):
        def finder(no, be): z = f.Regions(how, [q["share"], q["near"], q["size"]]); z.alt = X["picture"][k]; return z
        return layers(traces()[k], finder, "va", q, k)
    return make, {"share": (.5, .3, .8, log), "near": (6., 3., 14., log), "size": last, **LAYER}
def frames(algo, space, raw=False):
    def make(q, k):
        t = T["va"]; return follow(traces()[k], s.Frames(algo(q, t["noise"], t["between"]), t["noise"], t["between"], q.get("smooth", 30.), q["hold"], raw), X["va"][k])
    return make, {**space, **({} if raw else {"smooth": (30., 10., 80., log)}), "hold": (20, 5, 60, whole)}
def pv(cls, *names, **kw): return lambda q, n, b: cls([q[a] for a in names], **kw)
VA_SPACE = {k: ((getattr(cfg, k)), a, b, log) for k, (a, b) in cfg.IMPROVE_SETTINGS["va"].items() if k != "TISSUE_ORDER"}
VA_SPACE["TISSUE_ORDER"] = (cfg.TISSUE_ORDER, 1., 8., log)
def va(q, k): return run_tracker(traces()[k], TissueTracker(frame_noise(), settings=dict(q)))
def va_more(q, k):
    q = dict(q); share = q.pop("share"); x = X["rocket"][k] * .8
    return run_tracker(traces()[k], MoreTracker(frame_noise(), x, dict(noise=T["rocket"]["noise"] * .64, between=T["rocket"]["between"] * .64), share, q))
def nothing(q, k): return layers(traces()[k], lambda no, be: NoFinder(), "va", {"new": q["new"], "shortest": q.get("shortest", 40), "again": q.get("again", 20.), "pop": q.get("pop", 99.)}, k)

RAD = lambda d, a, b: (d, a, b, log)
def _hmm(cls, mode, pops):
    sp = dict(new=(1., -4., 8., lin), chance=(.003, 1e-6, .03, log), evidence=(.08, .01, .25, log))
    if pops: sp["pops"] = (1., .3, 3., log)
    if cls == "hmm": return frames(lambda q, n, b: s.Hmm([q["new"], q["chance"], q["evidence"], q.get("pops", 0.)], n, b), sp, True)
    sp["new"] = (.3, .02, 3., log)
    if mode: sp["kappa"] = (100., 20., 1000., log) if mode == 1 else (60., 20., 150., log)
    return frames(lambda q, n, b: s.Beam([q["new"], q["chance"], q["evidence"], q.get("pops", 0.), q.get("kappa", 0.)], n, b, mode), sp, True)
fade = lambda q: 1 - q["fading"]
FADE = (1e-3, 1e-4, 1e-2, log)
OLD = [
 ("VA", (va, VA_SPACE)), ("ROCKET", cusum("rocket")), ("LBP", cusum("lbp")), ("Needle events (pops per s)", cusum("events")), ("HOG", cusum("hog")),
 ("Haralick", cusum("haralick")), ("Cepstrum (MFCC)", cusum("cepstrum")), ("Brain electrode method", cusum("electrode")), ("Band levels", cusum("bands")), ("CUSUM", cusum("va")),
 ("Blocks (speaker recognition)", own(f.Blocks, dict(proof=RAD(4., .5, 20.), length=(25, 12, 60, whole)))),
 ("Wavelet maxima (soil)", looking(f.wavemax, dict(strength=RAD(2., .6, 8.)))),
 ("Only the pops", (nothing, LAYER)),
 ("Video background model", own(f.Video, dict(share=RAD(.2, .05, .6), votes=(15, 5, 40, whole)), alt=lambda k: X["picture"][k])),
 ("Bayesian change points", (lambda q, k: layers(traces()[k], lambda no, be: BayesianBorders(no, be, q["chance"], q["evidence"], int(q["memory"])), "va", q, k),
    dict(chance=RAD(.001, 1e-4, .01), evidence=RAD(.06, .03, .12), memory=(250, 150, 400, whole), **{**LAYER, "pop": (1., .5, 6., log), "shortest": (50, 30, 100, whole)}))),
 ("Likelihood ratio", looking(f.likelihood, dict(proof=RAD(4., .5, 20.), inside=RAD(.8, .3, 1.5)))),
 ("Self-similarity (Foote)", looking(f.foote, dict(size=(30, 16, 50, whole), novelty=RAD(.08, .01, .4)), every=2, longest=160)),
 ("Mumford-Shah", looking(f.mumford, dict(price=RAD(8., 2., 40.), inside=RAD(.5, .1, 1.5)), every=4)),
 ("Joining neighbours (soil)", looking(f.joining, dict(distance=RAD(15., 4., 100.)), every=5)),
 ("NEWMA", own(f.Newma, dict(times=RAD(2., .7, 6.), fast=(18, 8, 50, whole)))),
 ("EDMStream", frames(lambda q, n, b: s.EdmStream([q["radius"], q["distance"], fade(q)]), dict(radius=RAD(1., .4, 2.5), distance=RAD(2., .8, 5.), fading=FADE))),
 ("DenStream", frames(lambda q, n, b: s.DenStream([q["eps"], q["mu"], fade(q)]), dict(eps=RAD(1., .4, 2.5), mu=RAD(5., 1., 30.), fading=FADE))),
 ("pcStream", frames(pv(s.PcStream, "radius", "many"), dict(radius=RAD(1.2, .5, 3.), many=(20, 8, 60, whole)))),
 ("DBSTREAM", frames(lambda q, n, b: s.DbStream([q["radius"], q["shared"], fade(q)]), dict(radius=RAD(1., .4, 3.), shared=RAD(.1, .02, .4), fading=FADE))),
 ("ART", frames(pv(s.Art, "vigilance", "learning"), dict(vigilance=(.87, .75, .97, lin), learning=RAD(.05, .01, .3)))),
 ("BIRCH", frames(pv(s.Birch, "radius", "distance"), dict(radius=RAD(1., .4, 2.5), distance=RAD(2., 1., 5.)))),
 ("HMM, many paths", _hmm("beam", 0, False)), ("Dirichlet mixture", frames(pv(s.Dirichlet, "alpha", "evidence"), dict(alpha=(-3., -12., 3., lin), evidence=RAD(1., .2, 4.)))),
 ("HMM, many paths + pops", _hmm("beam", 0, True)),
 ("GWR", frames(pv(s.Net, "radius", "age", kind="gwr"), dict(radius=RAD(1., .4, 3.), age=(60, 15, 300, whole)))),
 ("Online k-means", frames(pv(s.KMeans, "radius"), dict(radius=RAD(2.2, 1., 5.)))), ("Gabor filters", cusum("gabor")),
 ("Felzenszwalb", regions(f.felzenszwalb, (10., 2., 40., log))),
 ("ClaSS", looking(f.clasp, dict(score=RAD(.92, .75, .995), width=(8, 3, 16, whole)), every=8, longest=260)),
 ("HMM + pops", _hmm("hmm", 0, True)), ("Chinese Whispers", frames(pv(s.Whispers, "radius"), dict(radius=RAD(1., .4, 3.)))),
 ("No borders at all", (nothing, dict(new=LAYER["new"]))), ("HMM", _hmm("hmm", 0, False)),
 ("Gaussian mixture", frames(pv(s.Gaussian, "radius", "memory"), dict(radius=RAD(2., .8, 5.), memory=RAD(200., 40., 1000.))))]
MIXED = [("Vote of four", None), ("VA + picture features", (va_more, {**VA_SPACE, "share": RAD(.3, .1, 1.)})), ("CUSUM + picture features", cusum("both"))]
NEW = [
 ("Page-Hinkley", looking(f.hinkley, dict(limit=RAD(25., 6., 120.), delta=RAD(.3, .05, 1.)))),
 ("Shiryaev-Roberts", looking(f.shiryaev, dict(odds=RAD(5., 1., 20.), evidence=RAD(1.5, .3, 6.)), longest=600)),
 ("EWMA chart", looking(f.ewma, dict(limit=RAD(2.5, 1.2, 8.), frames=(25, 8, 60, whole)), longest=600)),
 ("ADWIN", looking(f.adwin, dict(delta=RAD(.4, .05, 3.), inside=RAD(.1, .02, .6)))),
 ("KSWIN", looking(f.kswin, dict(alpha=RAD(3., .7, 15.), frames=(30, 15, 60, whole)))),
 ("FOCuS", looking(f.focus, dict(limit=RAD(5., 1.5, 25.), inside=RAD(.7, .2, 1.5)))),
 ("BOCPDMS", own(f.ModelSelection, dict(chance=RAD(.001, 1e-4, .01), evidence=RAD(.3, .1, 1.), memory=(250, 150, 400, whole)))),
 ("Kernel Scan-B (MMD)", looking(f.scanb, dict(limit=RAD(.15, .03, .6), block=(30, 15, 50, whole)), every=4)),
 ("RuLSIF", looking(f.rulsif, dict(limit=RAD(1., .25, 6.), frames=(35, 18, 60, whole)), every=6, longest=130)),
 ("Singular spectrum (SST)", looking(f.sst, dict(limit=RAD(.5, .05, 4.), length=(12, 7, 20, whole)), every=5, longest=100)),
 ("FLOSS (matrix profile)", looking(f.floss, dict(limit=RAD(.3, .08, .8), length=(12, 6, 25, whole)), every=6)),
 ("Nonparametric CPM", looking(f.cpm, dict(limit=RAD(3., 1., 15.)))),
 ("AR model divergence", looking(f.divergence, dict(limit=RAD(4., .5, 30.), bias=RAD(.1, .01, .5), frames=(25, 12, 60, whole)), alt=lambda k: ACF[k], every=6, longest=600)),
 ("DISTBIC / BIC", looking(f.distbic, dict(price=RAD(.4, .1, 1.5)), every=5)),
 ("Semi-Markov (HSMM)", _hmm("beam", 2, False)), ("Sticky HDP-HMM", _hmm("beam", 1, False)),
 ("Switching Kalman (IMM)", own(f.Switching, dict(sure=(.6, .3, .95, lin), jump=RAD(.3, .03, 2.), chance=RAD(.003, 1e-4, .05)))),
 ("Kalman innovation test", own(f.Innovation, dict(limit=RAD(4., 1.2, 20.), frames=(12, 5, 40, whole), drift=RAD(.005, 5e-4, .1)))),
 ("Needle force model", cusum("force")),
 ("CluStream", frames(pv(s.CluStream, "radius", "price"), dict(radius=RAD(1., .4, 2.5), price=RAD(.4, .05, 3.)))),
 ("D-Stream", frames(lambda q, n, b: s.DStream([q["width"], q["dense"], fade(q)]), dict(width=RAD(1.2, .5, 3.), dense=RAD(4., .5, 30.), fading=FADE))),
 ("ClusTree", frames(lambda q, n, b: s.ClusTree([q["radius"], q["distance"], fade(q)]), dict(radius=RAD(1., .4, 2.5), distance=RAD(1.2, .5, 3.), fading=FADE))),
 ("StreamKM++", frames(pv(s.StreamKM, "price"), dict(price=RAD(.4, .05, 3.)))),
 ("SOStream", frames(pv(s.SoStream, "radius", "neighbours"), dict(radius=RAD(1., .4, 3.), neighbours=(2, 1, 6, whole)))),
 ("CEDAS", frames(pv(s.Cedas, "radius", "needed", "energy"), dict(radius=RAD(.8, .3, 2.5), needed=RAD(3., .5, 15.), energy=RAD(2000., 300., 10000.)))),
 ("evoStream", frames(pv(s.EvoStream, "radius", "price"), dict(radius=RAD(1., .4, 2.5), price=RAD(.4, .05, 3.)))),
 ("DP-means", frames(pv(s.DpMeans, "radius"), dict(radius=RAD(2.2, 1., 5.)))), ("Leader clustering", frames(pv(s.Leader, "radius"), dict(radius=RAD(2.2, 1., 5.)))),
 ("Growing Neural Gas", frames(pv(s.Net, "radius", "age", kind="gng"), dict(radius=RAD(1., .4, 3.), age=(60, 15, 300, whole)))),
 ("SOINN", frames(pv(s.Net, "radius", "age", kind="soinn"), dict(radius=RAD(1., .4, 3.), age=(60, 15, 300, whole)))),
 ("StrAP (affinity)", frames(pv(s.StrAp, "radius", "price"), dict(radius=RAD(1.2, .5, 3.), price=RAD(2.2, .8, 6.)))),
 ("Fuzzy c-means (stream)", frames(pv(s.FuzzyC, "price", "fuzzy"), dict(price=RAD(.4, .05, 3.), fuzzy=(2., 1.4, 2.6, lin)))),
 ("Scattering transform", cusum("scattering")), ("MiniRocket", cusum("minirocket")), ("Gammatone (GFCC)", cusum("gfcc")), ("PLP", cusum("plp")), ("Spectral contrast", cusum("contrast")),
 ("Teager-Kaiser energy", cusum("teager")), ("Spectral kurtosis", cusum("kurtosis")), ("Wavelet packets", cusum("packet")), ("Permutation entropy", cusum("permutation")),
 ("Sample entropy", cusum("sampen")), ("Higuchi fractal dimension", cusum("higuchi")), ("Recurrence (RQA)", cusum("rqa")),
 ("SLIC superpixels", regions(f.slic, (40., 12., 120., log))), ("Watershed", regions(f.watershed, (25., 8., 70., log))), ("Tamura texture", cusum("tamura")),
 ("STA/LTA (earthquakes)", own(f.StaLta, dict(ratio=RAD(8., 2., 25.), short=(8, 3, 25, whole), long=(100, 40, 250, whole)), alt=lambda k: traces()[k].loud)),
 ("AIC picker (earthquakes)", (lambda q, k: layers(traces()[k], lambda no, be: _aic(no, q, k), "va", q, k), {**CUSUM, **LAYER})),
 ("Acoustic emission hits", cusum("emission"))]
MORE = [
 ("Spectral flux", own(o.Flux, dict(times=RAD(12., 3., 40.), memory=(80, 25, 250, whole)), alt=lambda k: X["picture"][k])),
 ("Z-score", own(o.ZScore, dict(limit=RAD(1.3, .6, 3.), lag=(80, 30, 200, whole), influence=RAD(.2, .02, 1.)))),
 ("MCUSUM (Crosier)", own(o.Crosier, dict(limit=RAD(15., 4., 80.), k=RAD(1.5, .5, 3.)))),
 ("Hotelling T2 chart", own(o.Hotelling, dict(limit=RAD(3., .8, 15.), frames=(25, 10, 50, whole)))),
 ("HDDM", own(o.Hddm, dict(chance=RAD(.8, .1, 3.), look=(4, 1, 8, whole)))),
 ("ChangeFinder", own(o.ChangeFinder, dict(limit=RAD(15., 3., 80.), forget=RAD(.02, .005, .1), smooth=(8, 3, 25, whole)))),
 ("Online kernel CUSUM", own(o.KernelCusum, dict(limit=RAD(.3, .05, 1.), width=RAD(1., .5, 2.5)))),
 ("Conformal martingale", own(o.Conformal, dict(limit=RAD(8., 1.5, 50.), eps=RAD(.6, .3, .95)))),
 ("Half-space trees", own(o.HalfSpace, dict(votes=RAD(20., 6., 60.), low=RAD(.6, .2, .95), window=RAD(150., 50., 500.)))),
 ("Adaptive filter (RLS)", own(o.Predictor, dict(votes=RAD(12., 3., 80.), times=RAD(1.4, 1.02, 3.), forget=RAD(.01, .002, .05)))),
 ("Echo state network", own(o.Echo, dict(votes=RAD(12., 3., 80.), times=RAD(1.4, 1.02, 3.), forget=RAD(.01, .002, .05)))),
 ("Particle filter", own(o.Particles, dict(chance=RAD(.001, 1e-6, .02), evidence=RAD(.1, .02, .5)))),
 ("Subspace tracking (Oja)", own(o.Subspace, dict(votes=RAD(25., 5., 150.), times=RAD(2., 1.1, 5.), learn=RAD(.01, .003, .05)), alt=lambda k: X["picture"][k])),
 ("Kohonen map (SOM)", frames(pv(o.Som, "distance", "rate", "reach"), dict(distance=RAD(1., .3, 3.), rate=RAD(.05, .01, .3), reach=RAD(.6, .3, 1.5)))),
 ("ECM (evolving clusters)", frames(pv(o.Ecm, "limit"), dict(limit=RAD(1.5, .5, 4.)))),
 ("AutoCloud (TEDA)", frames(pv(o.AutoCloud, "m", "spread"), dict(m=RAD(2., 1., 4.), spread=RAD(.6, .1, 3.)))),
 ("HPStream", frames(pv(o.HpStream, "radius", "directions", "fading"), dict(radius=RAD(1.4, .6, 4.), directions=(4, 2, 7, whole), fading=FADE))),
 ("RPCL", frames(pv(o.Rpcl, "learn", "rival", "spread"), dict(learn=RAD(.03, .005, .15), rival=RAD(.05, .005, .3), spread=RAD(1., .3, 3.)))),
 ("Variational DP mixture", frames(pv(o.Variational, "alpha", "evidence", "fading"), dict(alpha=RAD(.5, .001, 20.), evidence=RAD(2., .3, 10.), fading=FADE)))]
BATCH = ["Wavelet maxima (soil)", "Self-similarity (Foote)", "Mumford-Shah", "Joining neighbours (soil)", "Felzenszwalb", "Chinese Whispers", "RuLSIF", "Singular spectrum (SST)", "DISTBIC / BIC", "SLIC superpixels", "Watershed"]
def _aic(no, q, k): z = f.AicPicker(no, q["limit"], q["votes"], q["smooth"]); z.alt = traces()[k].loud; return z
ALL = {n: m for n, m in OLD + MIXED + NEW + MORE}
ONLINE = [n for n in ALL if n not in BATCH]
assert len(OLD) == 39 and len(NEW) == 50 and len(MORE) == 19 and len(ONLINE) == 100 and len(ALL) == 111

def _alone(name):
    """the method by itself: without the pops of VA's front end"""
    make, space = ALL[name]
    if name.startswith("VA"):
        sp = {k: v for k, v in space.items() if not k.startswith("BREAK_")}; return (lambda q, k: make({**q, "BREAK_PER_DB": 0.}, k)), sp
    return make, {k: v for k, v in space.items() if k != "pop"}
ALONE = {n + " | alone": _alone(n) for n in ALL if ALL[n] and n != "Only the pops" and ("pop" in ALL[n][1] or n.startswith("VA"))}
def draw(space, tries, seed=0):
    """the default settings, then random ones"""
    r = np.random.RandomState(seed); out = [{k: v[0] for k, v in space.items()}]
    for _ in range(tries - 1):
        q = {}
        for k, (d, a, b, how) in space.items():
            u = r.rand(); v = a + u * (b - a) if how == lin else a * (b / a) ** u
            q[k] = int(round(v)) if how == whole else float(v)
        out.append(q)
    return out
def one(job):
    name, k, q = job; load(); tr = traces()[k]; e, l = (ALL.get(name) or ALONE[name])[0](q, k); return score(tr, e, l) if tr.parts else (order_score(tr, e) if tr.kind == "order" else demo_score(tr, e))
