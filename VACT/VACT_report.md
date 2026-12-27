# VACT and 100 online methods: the report

> **This report is outdated and has faults.** They are listed in [VACT_report_200.md](VACT_report_200.md).

Vibro-acoustic tissue classification with a needle and a piezo sensor. All methods ran on the same recordings from the VA folder.

![The comparison](comparison_100.png)

## 1. The answer first

- **Are all of them online? No.** Of the 92 methods I had at first (your 39, the list of 50, 3 combinations), 11 are not online by nature. They look at a whole picture at once and only run live with a sliding window. I put them in a block of their own and added 19 real online methods, so that there are 100.
- **The best code is VACT.** On 120 new exam sessions it shows the right layer **72.2 %** of the time live and **78.1 %** after the last pause. VA, as you sent it, has 65.6 % and 63.8 %.
- **Live, VACT is first but not alone at the top.** 28 other methods are within 2 points. That is less than the uncertainty. After the pause VACT leads by 3 points or more. Against VA and ROCKET that is clearly more than chance would give, against Haralick only just; against Tamura, Acoustic emission hits and Cepstrum a tie is still possible.
- **On your five marked recordings** VACT has 94.3 % live and 93.9 % at the end; VA has 91.1 % and 94.6 %. That is a tie, and no proof for either: VA's settings were improved with exactly these five, and VACT was designed with them.

## 2. What "online" means here

A method counts as online if it gets one moment (10 ms) after the other, has a memory of limited size, and never uses what comes later.

I tested the last point for all 111 methods and VACT. Four sessions were cut off in the middle, and everything was computed again on the shorter recording. Up to the cut, what was shown live had to be exactly the same. Result: **no method uses the future.** This test also caught mistakes of my own in an early version, which are repaired: the quiet level had been taken from the end of the recording, and some texture numbers had wrapped around from the end to the start.

The 11 that are not online by nature: Wavelet maxima, Self-similarity (Foote), Mumford-Shah, Joining neighbours, Felzenszwalb, Chinese Whispers, RuLSIF, Singular spectrum (SST), DISTBIC / BIC, SLIC, Watershed.

## 3. The rules

| | |
|---|---|
| Input | The same for all: sound in 26 bands every 10 ms, the same contact, the same weights, the same pop detector |
| Shown | 120 ms after the needle, as in the app. "Live" = the label at that moment |
| Sessions | 5 marked recordings · 40 sessions glued from their layers · 11 recordings where only the order of the layers is known · the demo |
| Settings | 32 tries for every method. For each recording, the settings were chosen on sessions that do not contain it |
| Score | Share of the contact time with the right layer. Numbers may differ (tissue 1 can be foam or rubber), but the same material must get the same number |
| Exam | 120 more glued sessions, made after everything was decided. It was run twice, see section 7 |

## 4. Results by family (exam, live)

| Family | Methods | In the middle | The best | The last |
|---|---|---|---|---|
| Change detectors | 29 | 70.5 % | Shiryaev-Roberts 71.3, NEWMA, ADWIN and others 70.7 | BOCPDMS 60.8 |
| Picture (texture, filters) | 14 | 69.8 % | Tamura texture 71.3, Blocks 71.0 | Felzenszwalb 62.2 |
| Sound numbers | 12 | 68.3 % | Spectral flux 70.7, Cepstrum 70.5 | Gammatone 67.4 |
| Complexity | 4 | 67.8 % | Permutation entropy 68.2 | Higuchi 67.5 |
| Needle and events | 9 | 67.8 % | Acoustic emission hits 71.4, Only the pops 70.7 | Needle force model 62.0 |
| Combinations | 3 | 65.1 % | CUSUM + picture features 68.7 | VA + picture features 64.7 |
| Markov models | 8 | 64.5 % | Switching Kalman 69.1 | HMM, many paths 60.8 |
| Moment by moment (k-means, DenStream ...) | 31 | 60.5 % | ART 64.7, Leader clustering 64.6 | Kohonen map 56.3 |

VA has 65.1 % here with settings from the 32 tries, and 65.6 % with its own. "Vote of four" is missing in the exam. "Moment by moment" includes "No borders at all" (57.7 %), which is only there for comparison.

## 5. What the comparison shows

1. **First borders, then compare whole layers.** Methods that put every 10 ms into a group on its own are at the bottom, whatever their name. This is also the answer to your first question: a Page-Hinkley kind of method (70.3 %) is better here than DenStream (59.8 %). Spectral flux has 70.7 % and Z-score 69.1 %.
2. **The needle finds most borders itself.** "Only the pops" (a border where the needle breaks through) has 70.7 %. Many change detectors chose settings with which they hardly ever fire, and six methods (Video background model, Self-similarity, NEWMA, ADWIN, FOCuS, MCUSUM) gave exactly the result of "Only the pops" in the exam. So their good places are partly the merit of the shared pop detector. The column "without pops" shows what each method can do alone:

| Without the shared pops, average live | |
|---|---|
| Spectral flux | 73.9 % |
| Page-Hinkley | 73.5 % |
| Wavelet packets | 73.4 % |
| Hotelling T2 | 73.0 % |
| **VACT** | **72.0 %** (place 8 of 73) |
| ROCKET | 69.1 % |
| Haralick | 64.9 % |
| VA | 64.6 % |
| Middle of all 73 | 64.1 % |

3. **Texture says more than color.** On the first 45 sessions the best five online methods are Haralick, Gabor, HOG, LBP and RQA. They ask what the pattern looks like, not which band is loud.
4. **The harder part is to recognize a tissue again.** When I gave a version of VACT the true numbers for its own layers, it gained about 10 points. That is why the second look at the pause helps so much.
5. **All methods miss the same borders.** In the last recording none of the better methods shows the short cardboard between rubber and foam. The thin foam in "Rubber, foam, sponge" is missed by almost all.

## 6. How VACT works

| Step | What happens | Taken from |
|---|---|---|
| Contact, force, background, weights, pops | unchanged | VA |
| Which tissue? | Haralick texture of the last 0.4 s, 7 numbers. Best match among the known tissues, or a new one | place 1 of the ranking |
| New layer? | CUSUM on the texture, or a pop, or CUSUM on the color | CUSUM, "Only the pops" |
| Second look | At every pause all layers are grouped again from scratch | VA |

Two things are new and came out of the tests:

- After a border everything is measured afresh, and for 0.4 s no votes are collected, because the picture still contains the old layer. That gives fewer false borders.
- The guard for the color. My first version of VACT listened only to texture. The app's own tests showed that it missed a border at which only the color changes. That version was dropped, also because plain Haralick was better once both were tuned equally long.

**Speed:** VACT needs 0.2 ms for every 10 ms of sound, all four methods of the app together 0.6 ms (measured on a 2.1 GHz server processor, not on your laptop).

**Tests:** All 248 tests of the app pass; before there were 236. Nine are new for VACT, and three more old tests now also run for the fourth method. Three old test files were adapted, because they expected three methods with "va" as the standard; now there are four, and the standard is "vact". No limit in a test was loosened. In all 57 sessions the app shows exactly the labels that were measured in the comparison.

## 7. What these numbers cannot say

- **There are only five marked recordings.** The 160 glued sessions are new situations, but made from the same layers. The ranges that I give come from the 10 pairs of recordings, and are wide.
- **VACT was built with the same five recordings,** and tuned longer than the others. With only 32 tries, like the others, it has 72.2 % live and 77.0 % at the end in the exam, and in the ranking it is level with Haralick (84.0 and 83.9 %). On a new board, a new needle or real tissue, all numbers can come out lower.
- **There were two exams.** In the first one VACT had 72.3 % live (level with ROCKET) and 78.7 % at the end. After that the tests of the app showed two faults, which I repaired without looking at exam sessions. Then I made 120 other sessions and ran the exam again for all methods. This report shows the second one. Between the two exams a method moved by 0.8 points in the middle, and by 3.9 at most (STA/LTA), so do not read much into 1 or 2 points.
- **VACT is not better everywhere.** In the 11 recordings with a known order it is level with VA live (77 and 78 %) and a little behind at the end (73 and 77 %). And foam and sponge still sound alike to it.
- **The second look can be wrong for a moment.** In the demo it splits one tissue into two numbers at 9 s and repairs that about 1.5 s later. In the end 8 of 8 insertions are right. The live score does not contain such a repainting, only what was shown at the needle.
- **A known weakness:** in a very even sound without crackling, VACT can give one tissue two numbers. With artificial plain noise and a short stop of the needle this happened in 10 of 24 sessions; with VA in none. If you see it on your board, choose method 2 (VA) in the panel.
- **My versions are my own.** I wrote all methods again for this sensor and this input. A bad place says that this version does not fit this task, not that the original is bad.

**The best next step** is not another method, but more labels: record new insertions, hold the number keys (Label), and run `python improve.py --check`. Ten new marked recordings would tell more than another hundred methods.

## 8. Files

| File | What is in it |
|---|---|
| `comparison_100.png` | The picture: strips of all methods, and the scores |
| `comparison_100.csv` | All 112 rows: scores, borders, exam, speed, settings, and one line on what each method does |
| `VACT.zip` | The app with VACT as the standard method. Start it as before: `python main.py`. Your own recordings are not in it, to keep it small: copy `data.zip`, `new data`, `new data2` and `v` from your VA folder if you need them there |
