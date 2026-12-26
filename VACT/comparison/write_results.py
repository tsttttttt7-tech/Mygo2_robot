"""CSV of everything, and the comparison picture."""
from figure import *
from meta import FAMILY, TEXT
import csv
def rows_of(R):
    S = table(R); on = sorted([n for n in R if n in ONLINE], key=lambda n: -S[n]["live"]); ba = sorted([n for n in R if n in BATCH], key=lambda n: -S[n]["live"]); src = {**{n: "first list (39)" for n, _ in OLD}, **{n: "combination" for n, _ in MIXED}, **{n: "second list (50)" for n, _ in NEW}, **{n: "added (19)" for n, _ in MORE}}
    ca = pickle.load(open(os.path.join(CACHE, "causal.pkl"), "rb")); out = []
    for n in ["VACT"] + on + ba:
        s_ = S[n]; f_ = lambda k, d=1: "" if np.isnan(s_[k]) else round(100 * float(s_[k]), d)
        out.append({"rank": "" if n == "VACT" or n in BATCH else on.index(n) + 1, "method": n, "online": "no (sliding window)" if n in BATCH else "yes", "family": "new" if n == "VACT" else FAMILY[n], "list": src.get(n, "new"), "what it does": "texture of the picture names the tissue; borders by CUSUM on texture and color, and pops; second look at every pause" if n == "VACT" else TEXT[n],
            "live, 5 marked recordings %": f_("real"), "live, 40 new sessions %": f_("new"), "live, average %": f_("live"), "live, 120 exam sessions %": f_("exam"), "end, average %": f_("end"), "end, 120 exam sessions %": f_("exam_end"), "live, average, without pops %": f_("alone"), "borders found %": f_("found"), "false borders per session": round(float(s_["false"]), 2), "order right, 11 recordings %": f_("order"), "demo %": f_("demo"),
            "frames that used the future": ca.get(n, ("", 0))[0], "ms per 10 ms frame": round(ca.get(n, (0, np.nan))[1], 3), "settings": "; ".join(f"{a}={round(float(b), 4):g}" if isinstance(b, (int, float, np.integer, np.floating)) else f"{a}={b}" for a, b in R[n]["settings"].items())})
    return out
if __name__ == "__main__":
    load(); R = pickle.load(open(os.path.join(CACHE, "final.pkl"), "rb")); rows = rows_of(R)
    with open(os.path.join(HERE, "comparison_100.csv"), "w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows"); draw_figure(R, os.path.join(HERE, "comparison_100.png"))
