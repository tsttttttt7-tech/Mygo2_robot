# VACT: live tissue clustering with a needle and a piezo sensor

VACT names the tissue by the texture of its sound picture, finds borders by a change of texture, a
change of color or a pop, and groups all layers again at every pause. No training with labels.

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
