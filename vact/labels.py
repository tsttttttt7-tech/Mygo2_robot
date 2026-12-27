"""The labels of a person: which tissue is the needle REALLY in, and from when to when?

While labeling is on, a number key is held down as long as the needle is in that tissue:
pressing 1 begins T1, releasing it ends T1. The clustering never sees these labels. They
are the wanted result ("desired"), to compare the methods with (label_score.py) and to find
better settings (improve.py).

They are saved in a small table next to the recording, labels.csv:

    start_s,end_s,tissue
    1.930,4.500,T1
    4.620,8.450,T2

Time that is not in the table was not labeled. There is no window in here, so scripts can
use this file, too.
"""
import csv
import os

from config import LABEL_LEAST_MS, SAMPLE_RATE
from replay import OWN_FILES

HEAD = ("start_s", "end_s", "tissue")
SKIP = (".venv", "venv", "demo", "docs", "tests", "__pycache__")    # no recordings here
COPIES = ("signal_clean.wav",)


class LiveLabels:
    """The labels of the running signal, in sample numbers."""

    def __init__(self, rate=SAMPLE_RATE):
        self._least = int(LABEL_LEAST_MS / 1000.0 * rate)
        self.clear()

    def clear(self):
        self._done = []                  # [(tissue, first sample, last sample + 1), ...]
        self._down = []                  # keys that are held down, the newest one last
        self._since = 0                  # where the label in progress began
        self.changed = False             # did a person label something?

    @property
    def any(self):
        return bool(self._done or self._down)

    @property
    def now(self):
        """The tissue whose key is held down, or None."""
        return self._down[-1] if self._down else None

    def load(self, parts, first=0):
        """Labels that were saved before. first: sample number where their recording
        begins."""
        self.clear()
        self._done = [(k, a + first, b + first) for k, a, b in parts]

    def press(self, tissue, sample):
        """A key goes down: from here on, the needle is in this tissue. If another key is
        still down, its tissue ends here."""
        sample = self._not_before(sample)
        if not self.changed:                 # labels from before give way to new ones
            self._done = [(k, a, min(b, sample)) for k, a, b in self._done if a < sample]
        self.changed = True
        self._finish(sample)
        self._down = [k for k in self._down if k != tissue] + [tissue]

    def release(self, tissue, sample):
        """A key goes up. If another one is still down, its tissue goes on."""
        if tissue == self.now:
            self._finish(self._not_before(sample))
        self._down = [k for k in self._down if k != tissue]

    def release_all(self, sample):
        if self._down:
            self._finish(self._not_before(sample))
            self._down = []

    def _not_before(self, sample):
        return max(int(sample), self._since if self._down else 0,
                   self._done[-1][2] if self._done and self.changed else 0)

    def _finish(self, sample):
        if self._down and sample - self._since >= self._least:
            self._done.append((self.now, self._since, sample))
        self._since = sample

    def undo(self, sample=None):
        """Delete the last label (that began before this sample: in a replay, there may be
        saved ones that nobody has seen yet). Returns its tissue, or None."""
        for i in reversed(range(len(self._done))):
            if sample is None or self._done[i][1] < sample:
                if not self.changed:         # it is still where it was in the table
                    self._done = self._done[:i + 1]
                self.changed = True
                return self._done.pop(i)[0]
        return None

    def parts(self, first, last):
        """All labels between two sample numbers: [(tissue, first, last + 1), ...]. The one
        in progress goes on until `last`."""
        parts = list(self._done)
        if self._down:
            parts.append((self.now, self._since, max(last, self._since)))
        return [(k, max(a, first), min(b, last)) for k, a, b in parts
                if min(b, last) > max(a, first)]


# --- the table on the disk ---------------------------------------------------------------
def labels_file(recording):
    """The table that belongs to a recording."""
    folder, name = os.path.split(str(recording))
    if name in OWN_FILES:
        return os.path.join(folder, "labels.csv")
    return os.path.join(folder, os.path.splitext(name)[0] + ".labels.csv")


def write_labels(path, parts, rate=SAMPLE_RATE):
    """parts: (tissue, first sample, last sample + 1), counted from the start of the
    recording. The table is finished under another name first, so that a crash can never
    leave half of it behind."""
    unfinished = path + ".part"
    with open(unfinished, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(HEAD)
        out.writerows([f"{a / rate:.3f}", f"{b / rate:.3f}", f"T{k}"] for k, a, b in parts)
    os.replace(unfinished, path)


def read_labels(path, rate=SAMPLE_RATE):
    """The opposite of write_labels(). Also reads tables that a spreadsheet program has
    changed: these may use semicolons, and a comma in the numbers."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    split = ";" if lines and ";" in lines[0] else ","
    parts = []
    for n, row in enumerate(csv.reader(lines, delimiter=split)):
        if n == 0 or not any(cell.strip() for cell in row):
            continue
        try:
            a, b = (float(cell.replace(",", ".")) for cell in row[:2])
            k = int(row[2].strip().lstrip("Tt"))
        except (ValueError, IndexError):
            raise ValueError(f"{os.path.basename(path)}, row {n + 1}: a start, an end and "
                             "a tissue like T1 are needed") from None
        if k < 1 or b <= a:
            raise ValueError(f"{os.path.basename(path)}, row {n + 1}: the end must be after "
                             "the start, and tissues begin with T1")
        parts.append((k, int(round(a * rate)), int(round(b * rate))))
    parts.sort(key=lambda p: p[1])
    if any(q[1] < p[2] for p, q in zip(parts, parts[1:])):
        raise ValueError(f"{os.path.basename(path)}: two labels at the same time")
    return parts


def labels_of(recording, rate=SAMPLE_RATE):
    """The saved labels of a recording, [] = none."""
    path = labels_file(recording)
    return read_labels(path, rate) if os.path.isfile(path) else []


def find_recordings(folder):
    """All recordings in a folder and in the folders inside it. A recording saved by VA is a
    folder with several files: the untouched numbers of the board are taken, if they are
    there. Every other WAV file is a recording, too."""
    found = []
    for place, inside, files in os.walk(folder):
        inside[:] = sorted((d for d in inside if d not in SKIP and not d.startswith(".")),
                           key=str.lower)
        own = [name for name in OWN_FILES[:3] if name in files]
        if own:
            found.append(os.path.join(place, own[0]))
        found += [os.path.join(place, name) for name in sorted(files, key=str.lower)
                  if name.lower().endswith(".wav") and not name.startswith(".")
                  and name not in OWN_FILES + COPIES]
    return found
