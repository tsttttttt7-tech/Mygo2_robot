"""Measures the uneven steps of a needle board, for STATIC_STEPS in config.py.

Needed once for every new board. (The app says "steps of another board" if the
numbers in config.py do not fit the connected one.)

    1  Record about a minute with the new board and save it: air, and slow
       pushes into something soft and silent, such as rubber.
    2  python learn_steps.py "folder with the recording" [more folders]
    3  Copy the printed lines into config.py.

How it works: a slow push into something silent makes no sound. If there is sound
nevertheless, it is made by the converter: the voltage climbs over its uneven
steps like over a bad staircase. The script looks for the 64 corrections that
leave the least sound (least squares). 64, because the errors repeat: the
converter finds the last 6 bits always with the same small parts.
"""
import glob
import os
import sys
from itertools import islice

import numpy as np
from scipy.signal import firwin, oaconvolve, welch

from config import USB_SAMPLE_RATE
from static_filter import StaticFilter

STEPS = 64
BAND_HZ = (250.0, 9000.0)   # the sound that should disappear
PIECE = 4000                # samples looked at together (50 ms)
PUSH = 60.0                 # used only if the push covers so many steps in it ...
CALM = 2.5                  # ... and it is softer than this (steps)
JUMP = 4.0                  # a sample further off than this says nothing
MOST_SEC = 60.0             # so much pushing is enough, the same from everywhere
ROUNDS = 2                  # jumps are found better once the steps are known


def find(folders):
    names = [name for folder in folders for name in sorted(glob.glob(
        os.path.join(glob.escape(folder), "**", "raw_adc.npy"), recursive=True))]
    return [np.load(name, allow_pickle=False).astype(int) for name in names]


def filtered(raw, steps):
    """The recording after the static filter, not late."""
    f = StaticFilter(steps=steps)
    f.steps_fit = True                             # do not check, just do it
    return f.process(np.append(raw, np.full(f.lag, raw[-1])))[f.lag:]


def _band():
    fir = firwin(401, BAND_HZ, fs=USB_SAMPLE_RATE, pass_zero=False)
    return fir - fir.mean()                        # nothing at all of 0 Hz


def _silent_pushes(raw, sound, band):
    """(codes, sound) of every piece in which the hand pushes and nothing is
    heard."""
    m = raw.size // PIECE * PIECE
    for code, y in zip(raw[:m].reshape(-1, PIECE), sound[:m].reshape(-1, PIECE)):
        way = np.abs(np.diff(y.reshape(10, -1).mean(axis=1))).sum()
        if way > PUSH and 5 < code.min() and code.max() < 4090 \
                and np.convolve(y, band, "valid").std() < CALM:
            yield code, y


def learn(recordings):
    """The error of each of the 64 steps, and the seconds of pushing used."""
    band, error = _band(), np.zeros(STEPS)
    share = int(MOST_SEC * USB_SAMPLE_RATE / PIECE / len(recordings)) + 1
    for _ in range(ROUNDS):
        a, b, used = np.zeros((STEPS, STEPS)), np.zeros(STEPS), 0
        for raw in recordings:
            pushes = _silent_pushes(raw, filtered(raw, error), band)
            for code, y in islice(pushes, share):
                x = code + error[code % STEPS]
                good = np.abs(x - y) < JUMP
                x = np.where(good, x, y)
                # one row for each step: 1 where this step occurs
                rows = np.zeros((STEPS, PIECE), dtype=np.float32)
                rows[code[good] % STEPS, np.flatnonzero(good)] = 1.0
                rows = oaconvolve(rows, band[None].astype(np.float32), "valid",
                                  axes=1)
                a += rows @ rows.T
                b -= rows @ np.convolve(x, band, "valid")
                used += PIECE
        if used < 2 * USB_SAMPLE_RATE:
            raise SystemExit("Too few slow, silent pushes in these recordings.")
        a += 1e-3 * np.trace(a) / STEPS * np.eye(STEPS)      # rare steps: stay
        error = error + np.linalg.solve(a, b)
    return error - error.mean(), used / USB_SAMPLE_RATE


def static(recordings, steps):
    """How loud it is between 0.3 and 4 kHz in the calmest second (dB)."""
    best = []
    for raw in recordings:
        y, seconds = filtered(raw, steps), []
        for i in range(0, y.size - USB_SAMPLE_RATE + 1, USB_SAMPLE_RATE):
            f, p = welch(y[i:i + USB_SAMPLE_RATE], USB_SAMPLE_RATE, nperseg=4096)
            seconds.append(p[(f > 300) & (f < 4000)].sum())
        if seconds:
            best.append(10.0 * np.log10(min(seconds)))
    return float(np.mean(best)) if best else 0.0


def main(folders):
    recordings = find(folders)
    if not recordings:
        raise SystemExit(__doc__)
    error, seconds = learn(recordings)
    better = static(recordings, error) - static(recordings, None)
    print(f"# {len(recordings)} recordings, {seconds:.0f} s of pushing. Static "
          f"between 0.3 and 4 kHz: {better:+.1f} dB")
    print("STATIC_STEPS = (")
    for i in range(0, STEPS, 8):
        print("    " + ", ".join(f"{v:.2f}" for v in error[i:i + 8]) + ",")
    print(")")


if __name__ == "__main__":
    main(sys.argv[1:])
