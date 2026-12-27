"""the 230 candidates + the niche ones"""
from registry import *
import registry, niche
def hears_picture(c, space):
    def make(q, k):
        def finder(no, be): z = c(no, be, q); z.alt = M.X["picture"][k]; return z
        return M.layers(traces()[k], finder, "va", q, k)
    return make, {**space, **FREE}
class PpmPicture(niche.Ppm):
    def step(self, t, x, w): return super().step(t, x, w)
for n, (c, sp, src) in niche.NICHE.items(): put(n, hears_picture(c, sp) if n in niche.PICTURE else border(c, sp), "anomaly detector" if "times" in sp and "votes" in sp else "change detector", src, "")
for n, (c, sp, src) in niche.CLUSTER.items(): put(n, M.frames((lambda c: lambda q, no, be: c(q))(c), sp), "stream clustering", src, (c.__doc__ or "").strip().split("\n")[0])
NEWONES = list(niche.NICHE) + list(niche.CLUSTER)
FAILED2 = {"Baer-Kradolfer picker": .710, "COBWEB / CLASSIT": .663, "ART 2-A": .770, "Immune network (aiNet)": .765}   # less than 80 on the artificial sounds with every setting
if not any(a.endswith(("check_all.py", "check_online.py")) for a in __import__("sys").argv[:1]):
    for n in FAILED2: del P[n]; NEWONES.remove(n)
PLUS = [n + " + pops" for n in ("High-frequency content", "OCDD (one-class judge)", "Trigg's tracking signal", "SPLL", "MOSUM", "Kuiper test", "SPOT (extreme values)", "Data depth chart", "LSDD", "Kurtosis picker (PAI-K)")]
for n in PLUS: a = P[n[:-7]]; put(n, (a["make"], {**a["space"], "pop": M.LAYER["pop"]}), "hybrid", a["source"], "")
if "plus" in __import__("sys").argv: __import__("sys").argv.remove("plus"); NEWONES = PLUS
