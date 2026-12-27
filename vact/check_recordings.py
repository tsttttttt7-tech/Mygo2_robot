"""Are these recordings good enough to teach VACT? Checks them before teach.py learns from them.

    python check_recordings.py "/folder/with/recordings"
    python check_recordings.py --names apple,squishy "folder 1" "folder 2"

It changes nothing. For every recording it says what is wrong with it, if anything, and at
the end what is still missing in the whole collection:

    noticed    share of the labeled time in which VA noticed the contact
    sound      share of the labeled time in which something could be heard. Soft tissue can
               be almost silent, so a low number is only a hint
    clipped    share of the labeled time lost because the signal was too strong
"""
import argparse
import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np

from config import QUIET_MARGIN_DB, SAMPLE_RATE
from labels import find_recordings, labels_of
from offline import listen, run
from replay import load_recording
from teach import names_for

# Rules of thumb, not measured limits
AIR_SEC = 0.5                # still in the air before the first tissue
LEAST_SEC = 0.5              # a shorter layer teaches little
LEAST_NOTICED = 0.8
LEAST_SOUND = 0.1
MOST_CLIPPED = 0.05
EACH = 3                     # recordings of every tissue: what teach.py asks for
GOOD = 10                    # ... and what is worth aiming for


class Checked(NamedTuple):
    path: str
    order: list                # the tissues, in the order in which the needle met them
    noticed: float = 0.0
    sound: float = 0.0
    clipped: float = 0.0
    problems: tuple = ()
    usable: bool = False       # can teach.py learn from it at all?


def check(path, given=()):
    """One recording."""
    try:
        parts = labels_of(path)
        if not parts:
            return Checked(path, [], problems=(
                "no labels: replay it with Label ON and hold the number keys",))
        heard = listen(load_recording(path))
    except (ValueError, OSError) as wrong:
        return Checked(path, [], problems=(f"cannot be read: {wrong}",))
    names = names_for(path, {k for k, _, _ in parts}, given)
    spans = [(names[k], a / SAMPLE_RATE, b / SAMPLE_RATE) for k, a, b in parts]
    inside = np.zeros(heard.times.size, bool)
    for _, a, b in spans:
        inside |= (heard.times >= a) & (heard.times < b)
    order = [name for name, _, _ in spans]
    if not inside.any():
        return Checked(path, order, problems=("the labels lie outside the recording",))

    problems = []
    start = spans[0][1]
    air = heard.times < start - 0.1
    if start < AIR_SEC:
        problems.append(f"only {start:.1f} s of air before the first label: hold the needle "
                        "still for 1 s first")
    if np.isnan(heard.slow).all():
        problems.append("no raw_adc.npy, so the force of the hand is missing")
    noticed = float((run(heard, methods=("va",))["va"].end[inside] > 0).mean())
    clipped = float(heard.lost[inside].mean())
    sound = 1.0
    if air.sum() >= 10:
        rise = heard.levels - np.median(heard.levels[air], axis=0)
        regions = (rise[:, :-2] + rise[:, 1:-1] + rise[:, 2:]) / 3.0
        sound = float((regions[inside].max(axis=1) > QUIET_MARGIN_DB).mean())
    if noticed < LEAST_NOTICED:
        problems.append(f"contact noticed in only {100 * noticed:.0f} % of the labeled time: "
                        "are the labels in the right place? Is the signal strong enough?")
    if sound < LEAST_SOUND:
        problems.append("almost silent: more gain, or fix the piezo closer to the needle")
    if clipped > MOST_CLIPPED:
        problems.append(f"signal too strong in {100 * clipped:.0f} % of the labeled time: "
                        "less gain")
    short = sorted({name for name, a, b in spans if b - a < LEAST_SEC})
    if short:
        problems.append(f"very short layer: {', '.join(short)}")
    return Checked(path, order, noticed, sound, clipped, tuple(problems), True)


def missing(checked):
    """What the whole collection still needs."""
    good = [c for c in checked if c.usable]
    out = []
    if len(good) < EACH:
        out.append(f"{len(good)} labeled recordings. teach.py needs at least {EACH}")
    names = sorted({name for c in good for name in c.order})
    if len(names) == 1:
        out.append(f"only one tissue ({names[0]}): a second one is needed to tell them apart")
    for name in names:
        n = sum(name in c.order for c in good)
        if n < EACH:
            out.append(f"{name}: {n} recording{'s' * (n != 1)}, at least {EACH} are needed")
        elif n < GOOD:
            out.append(f"{name}: {n} recordings are enough to try, {GOOD} are much better")
    # Always first, or never first: then VACT may learn "how deep", not "which tissue"
    several = [c.order for c in good if len(set(c.order)) > 1]
    for name in names:
        first = [order[0] == name for order in several if name in order]
        if len(first) >= 2 and len(set(first)) == 1:
            out.append(f"{name} is {'always' if first[0] else 'never'} the first tissue: record "
                       "some in another order, or alone")
    return out


def _check(job):
    return check(*job)


def main(said=None):
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("folders", nargs="+", help="folders with recordings")
    ask.add_argument("--names", default="", help="names of T1, T2 ..., with commas")
    said = ask.parse_args(said)
    given = tuple(n.strip() for n in said.names.split(",") if n.strip())
    paths = [p for folder in said.folders for p in find_recordings(folder)]
    if not paths:
        print("No recordings found there.")
        return
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        checked = list(pool.map(_check, [(p, given) for p in paths]))
    print("noticed   sound  clipped   recording")
    for c in checked:
        numbers = f"{100 * c.noticed:5.0f} % {100 * c.sound:5.0f} % {100 * c.clipped:6.0f} %" \
            if c.usable else "      -       -        -"
        folder, name = os.path.split(c.path)
        print(f"{numbers}   {os.path.basename(folder)}/{name}: {', '.join(c.order) or '?'}")
        for problem in c.problems:
            print(f"{'':28}! {problem}")
    todo = missing(checked)
    print("\nThe whole collection:")
    for line in todo or ["looks good"]:
        print(f"  - {line}")
    if sum(c.usable for c in checked) >= EACH:
        print('\nNext: python teach.py with the same folders. It tests itself.')


if __name__ == "__main__":
    main()
