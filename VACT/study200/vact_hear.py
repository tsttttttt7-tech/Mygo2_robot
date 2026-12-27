"""Runs in its own process, in which only the app VACT exists: what does the app hear and say? in.pkl -> out.pkl"""
import sys, os, pickle; APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vact", "VA"); sys.path[0] = APP
for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[_n] = "1"
from concurrent.futures import ProcessPoolExecutor
def one(job):
    import offline, teach; levels, lost, slow, times, parts = job; h = offline.Heard(levels, lost, slow, times); q = offline.run(h, None, ("vact",))["vact"]; s, live = teach.hear(h, parts); assert (q.live == live).all(); return tuple(s), live, q.end
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool: out = list(pool.map(one, pickle.load(open(sys.argv[1], "rb"))))
    pickle.dump(out, open(sys.argv[2], "wb"))
