"""Check the ranking yourself. Needs only Python and numpy, and none of my other files.

    python check_it_yourself.py "/folder/with/your/new/recordings"

live_labels.npz holds what every method showed live on your new recordings: one number per 10 ms (0 = no contact). This script reads YOUR labels.csv
files, compares them with it frame by frame, and works out the column "new" of the ranking (the csv file next to this script) again, in the simplest way I know:
try every way to give the numbers of a method to your tissues, and take the best. Then it averages old and new, sorts, and compares with my list."""
import csv, glob, itertools, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EDGE = 0.1        # the first and last 0.1 s of a label do not count
def marks(path):
    return [(row["tissue"], float(row["start_s"]), float(row["end_s"])) for row in csv.DictReader(open(path, encoding="utf-8-sig"))]
def right(parts, shown, times):
    """every tissue counts the same: share of its time that has "its" number, averaged over the tissues"""
    tissues = sorted({p[0] for p in parts}); numbers = sorted(set(shown.tolist()) - {0}) + [-1] * len(tissues); best = 0.0
    inside = {t: np.zeros(len(times), bool) for t in tissues}
    for t, a, b in parts: inside[t] |= (times >= a + EDGE) & (times < b - EDGE)
    for given in itertools.permutations(numbers, len(tissues)):
        best = max(best, sum((shown[inside[t]] == n).mean() for t, n in zip(tissues, given)) / len(tissues))
    return best
def main():
    data = np.load(os.path.join(HERE, "live_labels.npz")); names, recordings = [str(n) for n in data["methods"]], [str(r) for r in data["recordings"]]; found = {}
    for place, _, files in os.walk(sys.argv[1]):
        if "labels.csv" in files and os.path.basename(place) in recordings: found[os.path.basename(place)] = marks(os.path.join(place, "labels.csv"))
    missing = [r for r in recordings if r not in found]
    if missing: sys.exit(f"Not found: {missing}")
    new = {n: np.mean([right(found[r], data[f"labels_{i}"][k], data[f"times_{i}"]) for i, r in enumerate(recordings)]) for k, n in enumerate(names)}
    table = [q for q in csv.DictReader(open(sorted(glob.glob(os.path.join(HERE, "ranking_*.csv")))[-1], encoding="utf-8-sig"))]; worst = max(abs(100 * new[q["method"]] - float(q["new_live_percent"])) for q in table)
    mine = sorted(table, key=lambda q: -(100 * new[q["method"]] + float(q["old_live_percent"])) / 2); again = [(100 * new[q["method"]] + float(q["old_live_percent"])) / 2 for q in table]; same = all(a >= b - 1e-3 for a, b in zip(again, again[1:]))
    for i, q in enumerate(mine[:10], 1): print(f"{i:3d}  {(100 * new[q['method']] + float(q['old_live_percent'])) / 2:5.1f}  {q['method']}")
    print(f"\n{len(table)} methods, {len(recordings)} recordings. Largest difference to the list: {worst:.4f} percent points. Same order: {'yes' if same else 'NO'}")
if __name__ == "__main__": main()
