"""Uses your labels: which method is right, and are there better settings?

    python improve.py                      all labeled recordings in this folder
    python improve.py "/some/folder"       ... or in another one
    python improve.py --check              only compare the four methods (a few seconds)
    python improve.py --method rocket      better settings for another method than VA

It runs the method over all labeled recordings, again and again with other settings
(section 8 of config.py says which ones), and measures how well it agrees with the labels. It
changes nothing by itself. At the end it says what to write into config.py, if that is
really better.

Really better? Among many tries, one always looks good just by luck. So two things must be
true: the gain is there on recordings that had no part in the choice (the best settings are
chosen with all recordings except one, and tested on that one; each recording has its turn),
and pure luck would hardly ever make the best of so many tries look this good.
"""
import argparse
import os
import sys

# as in main.py: before numpy is loaded for the first time
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np

import config as cfg
from label_score import compare
from labels import find_recordings, labels_of
from offline import listen, run
from replay import load_recording
from tissue_methods import METHODS

NAMES = {"vact": "VACT", "va": "VA", "rocket": "ROCKET", "bayes": "Bayesian"}


class Case(NamedTuple):
    """One labeled recording."""
    name: str
    heard: tuple               # see offline.py
    parts: list                # its labels: [(tissue, start, end), ...] in seconds


class Result(NamedTuple):
    """How well one method did on one recording."""
    end: float                 # share of the labeled time that is right in the end
    live: float                # ... at the moment when it appeared on the screen
    found: int                 # borders found ...
    borders: int               # ... of so many
    false: int

    @property
    def value(self):
        return (self.end + self.live) / 2.0


# --- the recordings ----------------------------------------------------------------------
def load_cases(folder, say=print):
    """All recordings in the folder that have labels."""
    cases = []
    for path in find_recordings(folder):
        try:
            parts = labels_of(path)
            if parts:
                name = os.path.relpath(path, folder)
                if os.path.dirname(name):        # a folder of VA: the folder is the name
                    name = os.path.dirname(name) if name.endswith(".npy") else name
                cases.append(Case(name, listen(load_recording(path)),
                                  [(k, a / cfg.SAMPLE_RATE, b / cfg.SAMPLE_RATE)
                                   for k, a, b in parts]))
        except (ValueError, OSError) as exc:
            say(f"  left out: {path}: {exc}")
    return cases


def judge(case, settings=None, methods=METHODS):
    """-> {method: Result}. Nothing of the labels gets into the methods."""
    out = {}
    for method, said in run(case.heard, settings, methods).items():
        end = compare(case.parts, said.end, case.heard.times)
        live = compare(case.parts, said.live, case.heard.times)
        if end is not None:
            out[method] = Result(end.right, live.right, end.found, end.borders, end.false)
    return out


# --- trying settings ------------------------------------------------------------------------
def combinations(method, tries, seed=0):
    """What is tried: first the settings as they are, then some of them changed by chance
    (one to four at a time, within the limits in config.py)."""
    dice, limits = np.random.RandomState(seed), cfg.IMPROVE_SETTINGS[method]
    out, names = [{}], list(limits)
    while len(out) < tries + 1:
        chosen = dice.choice(len(names), dice.randint(1, 5), replace=False)
        new = {}
        for name in (names[i] for i in sorted(chosen)):
            low, high = limits[name]
            value = float(f"{np.exp(dice.uniform(np.log(low), np.log(high))):.2g}")
            new[name] = value
        out.append(new)
    return out


def choose(values):
    """values: one row per try (the first = settings as they are), one column per
    recording. Returns the number of the best try, and for every recording the number of the
    try that is best on all the OTHER recordings."""
    values = np.asarray(values, float)
    total = values.sum(axis=1)
    others = total[:, None] - values
    return int(np.argmax(total)), np.argmax(others, axis=0)


def luck(values, rounds=4000, seed=0):
    """How often would pure luck make the best try look as good as it does? If no setting
    were really better, each recording could just as well have turned out the other way
    round. So better and worse are swapped by chance, for whole recordings, many times, and
    each time the best of all tries is looked at. Returns the share from 0 to 1."""
    values = np.asarray(values, float)
    gain = values - values[0]                            # tries x recordings
    size = np.sqrt((gain ** 2).sum(axis=1))
    gain = gain / np.where(size > 1e-12, size, 1.0)[:, None]     # clear, not only large
    seen = gain[choose(values)[0]].sum()
    swap = np.random.RandomState(seed).choice([-1.0, 1.0], (rounds, gain.shape[1]))
    return float((1 + ((swap @ gain.T).max(axis=1) >= seen - 1e-9).sum()) / (1 + rounds))


def verdict(values):
    """Is the best try really better than the settings as they are? -> (yes or no, why)."""
    values = np.asarray(values, float)
    n = values.shape[1]
    if n < cfg.IMPROVE_ENOUGH:
        return False, (f"{n} labeled recordings are not enough to tell a better setting "
                       f"from luck. Label at least {cfg.IMPROVE_ENOUGH}.")
    best, others = choose(values)
    honest = float((values[others, np.arange(n)] - values[0]).mean())
    if best == 0 or honest < cfg.IMPROVE_LEAST:
        return False, "On recordings that had no part in the choice, nothing is gained."
    chance = luck(values)
    if chance > cfg.IMPROVE_LUCK:
        return False, (f"This may be luck: among so many tries, the best one looks this good "
                       f"in {100 * chance:.0f} % of the cases even if none is better.")
    return True, (f"On recordings that had no part in the choice, {100 * honest:.1f} % more "
                  f"is right.\nPure luck would do this in {100 * chance:.1f} % of the cases.")


_cases, _method = [], None


def _prepare(cases, method):
    global _cases, _method
    _cases, _method = cases, method


def _one(job):
    settings, i = job
    return judge(_cases[i], settings, (_method,))[_method]


# --- what is printed ---------------------------------------------------------------------------
def share(x):
    return f"{100 * x:3.0f} %"


def line(title, results):
    return (f"{title:<44}{share(np.mean([r.end for r in results])):>8}"
            f"{share(np.mean([r.live for r in results])):>9}"
            f"{sum(r.found for r in results):>9} of {sum(r.borders for r in results):<4}"
            f"{sum(r.false for r in results):>6}")


HEAD = f"{'':<44}{'right':>8}{'live':>9}{'borders':>14}{'false':>8}"


def check(cases, pool, say=print):
    """The four methods with the settings as they are."""
    results = list(pool.map(judge, cases))
    say(f"\n{'Agrees with your labels (at the end)':<60}"
        + "".join(f"{NAMES[m]:>10}" for m in METHODS))
    for case, r in zip(cases, results):
        name = case.name if len(case.name) < 59 else case.name[:57] + "…"
        say(f"{name:<60}" + "".join(f"{share(r[m].end):>10}" for m in METHODS))
    say("\n" + HEAD)
    for m in METHODS:
        say(line(NAMES[m], [r[m] for r in results]))
    say("\nright = share of the labeled time with the right tissue at the end, live = at the"
        "\nmoment when it appeared, borders = found between two layers, false = seen inside"
        "\na layer.")


def improve(cases, method, tries, workers, say=print):
    """Try other settings. Returns (better?, the best settings)."""
    settings = combinations(method, tries)
    jobs = [(s, i) for s in settings for i in range(len(cases))]
    results = []
    with ProcessPoolExecutor(workers, initializer=_prepare,
                             initargs=(cases, method)) as pool:
        for k, result in enumerate(pool.map(_one, jobs, chunksize=2)):
            results.append(result)
            if sys.stdout.isatty() and k % 5 == 0:
                print(f"\r  {100 * k // len(jobs)} %", end="", flush=True)
    if sys.stdout.isatty():
        print("\r        \r", end="")
    n = len(cases)
    rows = [results[i:i + n] for i in range(0, len(results), n)]
    values = [[r.value for r in row] for row in rows]
    best, others = choose(values)
    honest = [rows[k][i] for i, k in enumerate(others)]
    yes, why = verdict(values)
    say("\n" + HEAD)
    say(line("Settings as they are", rows[0]))
    say(line(f"Best of {tries} tries on these recordings", rows[best]))
    say(line("... tested on recordings it was not chosen for", honest))
    say("\n" + why)
    if yes:
        say("BETTER. To use it, change this in config.py:\n")
        for name, value in settings[best].items():
            say(f"    {name} = {value:g}".ljust(40) + f"# was {getattr(cfg, name):g}")
    else:
        say("RESULT: keep the settings as they are.")
    return yes, settings[best]


def main(arguments=None):
    ask = argparse.ArgumentParser(description="Uses your labels: which method is right, and "
                                  "are there better settings?")
    ask.add_argument("folder", nargs="?", help="where the labeled recordings are (also in "
                     "folders inside it)", default=os.path.dirname(os.path.abspath(__file__)))
    ask.add_argument("--check", action="store_true", help="only compare the four methods")
    ask.add_argument("--method", choices=METHODS, default="vact",
                     help="the method whose settings are tried")
    ask.add_argument("--tries", type=int, default=cfg.IMPROVE_TRIES)
    it = ask.parse_args(arguments)
    cases = load_cases(it.folder)
    layers = sum(len(c.parts) for c in cases)
    print(f"{len(cases)} labeled recordings with {layers} labels in {it.folder}")
    if not cases:
        print('Nothing to do yet. Switch on "Label" in the window and hold a number key while '
              "the needle is in a tissue.")
        return
    workers = max(1, min(cfg.IMPROVE_AT_ONCE, os.cpu_count() or 1))
    with ProcessPoolExecutor(workers) as pool:
        check(cases, pool)
    if not it.check:
        print(f"\nLooking for better settings for {NAMES[it.method]} ...", flush=True)
        improve(cases, it.method, it.tries, workers)


if __name__ == "__main__":
    main()
