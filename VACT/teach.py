"""Teaches VACT your tissues, so that it says their NAMES from the first moment on.

    python teach.py "/folder/with/labeled/recordings"
    python teach.py --names apple,squishy "folder 1" "folder 2"       T1 = apple, T2 = squishy
    python teach.py --forget                                          back to 1, 2, 3 ...

The recordings need labels (hold the number keys while you record or replay, then save).
Every tissue should be in at least three recordings. Without --names, the names are taken
from the name of the folder of each recording ("apple & squishy 3": T1 = apple, T2 =
squishy), if it has as many words as there are tissues. Otherwise they are called T1, T2 ...

Then VACT tests itself: every recording is left out once, and it has to name the tissues in
there. Only if that works better than without help, the tissues are saved (vact_known.npz)
and used from the next start on.
"""
import argparse
import os
import re

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import SAMPLE_RATE, TISSUE_MAX
from known_tissues import FILE, SIZE, Sound, teach
from labels import find_recordings, labels_of
from offline import LATE, frame_noise, listen
from replay import OWN_FILES, load_recording
from tissue_methods import TissueMethods

FILLERS = {"and", "und", "new", "test", "recording", "data"}


def hear(heard, parts=()):
    """Runs a recording through the live chain. parts: [(name, start, end), ...] (s).
    -> what KnownMethod gets to hear, and the live labels of VACT without help."""
    it = TissueMethods(frame_noise(), known=None)
    n = len(heard.levels)
    x, w, lost = np.zeros((n, SIZE)), np.zeros(n), np.zeros(n, bool)
    contact, untaught = np.zeros(n, bool), np.zeros(n, int)
    visits, now, first = [], None, 0
    for t in range(n):
        slow = heard.slow[t]
        it.step(heard.levels[t], bool(heard.lost[t]), None if np.isnan(slow) else slow)
        newest = it.va.newest
        if newest is not None and heard.lost[t] and t:
            x[t] = x[t - 1]                              # cut off: it counts nothing
        else:
            x[t] = np.r_[it._ears.described, newest[0] if newest is not None
                         else np.zeros(26)]
            w[t] = 0.0 if newest is None else it._w[t % len(it._w)]
        if it._visit != now:
            if now is not None:
                visits.append((first, it.va.ended, t))
            now = it._visit
            if now is not None:
                first = it.first
        if t >= LATE:
            contact[t - LATE] = it.va.labels[t - LATE] > 0
            untaught[t - LATE] = max(it.labels("vact")[t - LATE], 0)
    if now is not None:
        visits.append((first, None, n))
    end = np.maximum(it.labels("vact")[:n].astype(int), 0)
    untaught[max(0, n - LATE):] = end[max(0, n - LATE):]
    contact[max(0, n - LATE):] = end[max(0, n - LATE):] > 0
    pop = np.array([it.va.broke_through(max(0, q - 3)) for q in range(n)], float)
    return Sound(x, w, pop, visits, contact, it.va.labels[:n] > 0, heard.times,
                 list(parts)), untaught


def names_for(path, numbers, given=()):
    """{1: "apple", 2: "squishy"} for the labels T1, T2 of this recording."""
    numbers = sorted(numbers)
    if given:
        return {k: given[k - 1] if k <= len(given) else f"T{k}" for k in numbers}
    folder, name = os.path.split(path)
    title = os.path.basename(folder) if name in OWN_FILES else os.path.splitext(name)[0]
    words = [w for w in re.findall(r"[^\W\d_]+", title.lower()) if w not in FILLERS]
    if len(words) == len(numbers) == len(set(words)):
        return dict(zip(numbers, words))
    return {k: f"T{k}" for k in numbers}


def _hear(job):
    path, given = job
    parts = labels_of(path)
    if not parts:
        return None
    names = names_for(path, {k for k, _, _ in parts}, given)
    return hear(listen(load_recording(path)),
                [(names[k], a / SAMPLE_RATE, b / SAMPLE_RATE) for k, a, b in parts])


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("folders", nargs="*", help="folders with labeled recordings")
    ask.add_argument("--names", default="", help="names of T1, T2 ..., with commas")
    ask.add_argument("--forget", action="store_true", help="forget the known tissues")
    said = ask.parse_args()
    if said.forget:
        if os.path.isfile(FILE):
            os.remove(FILE)
        print("VACT knows no tissues any more. It numbers what it finds.")
        return
    given = tuple(n.strip() for n in said.names.split(",") if n.strip())
    paths = [p for folder in said.folders for p in find_recordings(folder)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        got = [(p, r) for p, r in zip(paths, pool.map(_hear, [(p, given) for p in paths]))
               if r is not None]
    several = {part[0] for _, (sound, _) in got for part in sound.parts}
    if len(several) >= TISSUE_MAX:
        print(f"{len(several)} tissues are too many. At most {TISSUE_MAX - 1} can be known.")
        return
    if len(got) < 3:
        print(f"{len(got)} labeled recordings are not enough. At least 3 are needed, better "
              "3 of every tissue.")
        return
    print(f"{len(got)} labeled recordings. Every one is left out once, and VACT has to name "
          "the tissues in it:\n\n   named right   without help")
    taught = teach([s for _, (s, _) in got], [u for _, (_, u) in got])
    for (path, (sound, _)), (right, alone) in zip(got, taught.each):
        marks = ", ".join(dict.fromkeys(p[0] for p in sound.parts))
        print(f"{100 * right:11.0f} % {100 * alone:12.0f} %   "
              f"{os.path.basename(os.path.dirname(path))}: {marks}")
    print(f"{100 * taught.names_right:11.0f} % {100 * taught.sorted_right:12.0f} %   "
          "on average")
    if taught.trusted:
        taught.model.save()
        print("\nSaved. From the next start on, VACT knows: " + ", ".join(taught.model.names))
    else:
        print("\nNot better than without help, so nothing was changed. More recordings of "
              "the same tissues may help.")


if __name__ == "__main__":
    main()
