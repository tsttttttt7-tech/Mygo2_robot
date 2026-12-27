# VACT: live tissue clustering with a needle and a piezo sensor

VACT names the tissue by the texture of its sound picture, finds borders by a change of texture, a
change of color or a pop, and groups all layers again at every pause. It needs no training. VACT 2 can
also be taught: with marked recordings it says the names of the tissues, if a self-test shows that this
works better.

## 200 online methods and a blind test

![The 200 best online methods](ranking_200.png)

VACT 2 is number 1. All methods, settings and rules were pushed before the new recordings were opened.
**Read the limits in the [report](VACT_report_200.md), too.**

| File | What is in it |
|---|---|
| [VACT_report_200.md](VACT_report_200.md) | The report: results, faults of the older comparison, how to check it, what not to conclude |
| [ranking_200.csv](ranking_200.csv) | Place 1 to 200, with scores, uncertainty, speed, source of the code |
| `study200/` | The program code, and `frozen.json` from before the blind test |
| `known_tissues.py`, `teach.py`, `test_known.py` | VACT 2: known tissues, teaching, tests |

## Can it reach 95 %?

Not honestly with these recordings. 72 more methods (62 of them niche or forgotten) and three new constructions were tested;
VACT stays number 1. [The report](VACT_report_95.md) shows the limit, and how 95 % could be faked. All 303 places:
[ranking_303.csv](ranking_303.csv).

![How high can it go?](why_not_95.png)

![All 303 methods](comparison_303.png)

## The older comparison of 100 methods

**It has faults**, see the new report: a shared helper (the pop detector) did the work of many methods, the last
test was not independent, and simple answers were not shown. It is kept here only for the record.

![VACT, 100 online methods and 11 others on the same recordings](comparison_100.png)

| File | What is in it |
|---|---|
| [VACT_report.md](VACT_report.md) | The report: rules, results, how VACT works, and what the numbers cannot say |
| [comparison_100.csv](comparison_100.csv) | All methods: scores, borders, speed, settings, what each one does |
| `vact.py`, `texture_features.py`, `vact_tables.npz` | The method. It is a part of the VA app and does not run without it |
| `test_vact.py` | Its tests (they belong into the folder `tests` of the app) |
| `comparison/` | The scripts of the comparison |

The VA app and the recordings are not in this repository. The scripts expect them next to their own
folder: the original app in `va2/VA`, the app with VACT in `vact/VA`, the recordings in `data/VA`.
Order: `make_vact_tables.py`, `bound.py` (the limits in the tables), `tune.py`, `tune.py alone`,
`final_vact.py`, `vact_alone.py`, `exam.py make`, `exam.py`, `causal.py`, `write_results.py`.
