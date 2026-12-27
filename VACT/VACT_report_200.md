# 200 online methods and VACT 2: what was tested, and how you can check it

## Result

**VACT 2 is number 1**, on the old recordings and on your new ones. Everything was decided and pushed to GitHub before the new recordings were opened.

| Place | Method | Score | Old recordings | New recordings (blind) |
|---|---|---|---|---|
| 1 | **VACT 2** (taught, tests itself) | **79.6 %** | 78.6 % | **80.6 %** |
| 2 | VACT without marks | 76.1 % | 78.6 % | 73.6 % |
| 3 | Wavelet packets + pops | 72.7 % | 76.6 % | 68.8 % |
| 4 | Probabilistic neural net (taught) | 71.2 % | 65.7 % | 76.7 % |
| 5 | Scattering transform + pops | 70.7 % | 71.6 % | 69.9 % |
| – | VA, your app as it was | 70.1 % | 71.8 % | 68.4 % |
| – | always showing the same number | 43.6 % | 37.9 % | 49.2 % |

The percent are the share of the time with the right tissue, live (120 ms behind the needle). Every layer counts the same. All 200 are in
`ranking_200.csv` and `ranking_200.png`.

## You were right about the old comparison

I checked my own work from last time and found real faults:

1. **Many of the 100 methods did not do their own work.** All of them got the pop detector of VA as a helper. In the last test, 7 methods had exactly
   the same score in all 120 sessions, because only the pops had decided. At least 16 were the same as "only the pops" in most sessions.
2. **The last test was not independent.** Its 120 sessions were glued from the same five recordings that I had used to tune the methods.
3. **The simple answers were missing.** "Always tissue 1" already got 51–56 % with the old score. Without that number, 70 % looks better than it is.

What is different now: every method works alone (helpers only in methods that are called hybrids), no two methods behave the same on the old recordings,
the simple answers are shown, and the new recordings were really new. (On the new recordings, two methods still gave the same answers: online
bagging and ADWIN bagging. They are closely related.)

## What was done

* **231 methods**, the best 200 are listed: 67 classifiers that learn from marked recordings, 41 hybrids, 35 change detectors, 25 stream clusterers, 23 sound
  descriptions, 5 anomaly detectors, 4 Markov models. 42 of them use published program code (river, scikit-learn, Vowpal Wabbit, PySAD). The others I wrote
  myself. "Best 200" means: best of these 231. Nobody can test all methods that exist.
* **Old data:** your 5 marked recordings and 40 sessions glued from them. Every method had 24 tries for its settings. The settings for a recording were
  chosen without that recording.
* **New data:** 8 marked recordings, apple → squishy. Classifiers learned from 7 of them and were tested on the 8th, in turn. All others got no marks.
* **Left out:** 10 methods that failed an easy artificial test (for example SOINN and river's k-means). No method looked into the future: every one was run
  again on recordings that were cut off in the middle, and nothing before the cut changed.

## Check it yourself

1. **The order of events.** Commit `64d7761` (27 December 2026, 09:30:30 UTC) contains all methods, settings, rules, and the check sum of your unopened zip
   file. The check sum must be the same as that of your file:

   ```bash
   sha256sum "recordings zip.zip"
   ```

   `593cd1d4bf0dac8af02df38422b1837a8c4bddacfd3277082e5b077a272bfb9f`. This proves what was fixed. That I did not open the file earlier, you have to take from me.
2. **The numbers.** Unpack `check_it_yourself.zip` (you got it in the chat; it is not in this repository). This small program (Python and numpy) uses nothing of mine except the labels every method showed. It compares them with *your* `labels.csv` files:

   ```bash
   python check_it_yourself.py "/folder/with/the/new/recordings"
   ```

   It gives the same 200 values and the same order.

## What you must not conclude

* **The exact places are not certain.** A difference of about 6 points can be luck. If the recordings are drawn again at random, VACT comes first in 96 % of
  the draws (taught 78 %, without marks 19 %). But place 50 could just as well be place 23 or 109.
* **On the new recordings alone, VACT 2 and k nearest neighbours are equal** (80.6 and 80.1 %).
* **Without marks, VACT was second on the new recordings.** LBP got 78.5 %, VACT 73.6 %.
* **The old places say almost nothing about the new ones** (rank correlation 0.05). Which method is good depends on the materials.
* **The old score is a little friendly to VACT**, because VACT was built with these recordings. The blind score is not.
* **All 8 new recordings are alike:** two layers, always apple first. Someone who knows when the needle stops, and just cuts every recording in the middle, gets
  77.5 %. Only three methods are better than that. Recordings with more layers and another order would be a much harder and better test.
* **8 + 5 recordings are few.** I checked what I could, but I cannot promise that there is no mistake left.

## What is new in VACT 2

You can teach it your tissues with marked recordings:

```bash
python teach.py "/folder/with/labeled/recordings"
```

Then it shows **names** (apple, squishy) and not only numbers. Before, it **tests itself**: it leaves out every recording once and only uses the names if that
works better than without. With your new recordings it does, and gives the right name 80 % of the time. With the old ones it does not, so it goes on without them.

Weak points:

* In the recording "apple and squishy" it called all of the squishy "apple" (48 % right). In the other 7 it was 67–99 %.
* **It does not notice a tissue it was not taught.** In "rubber and squishy" it called the rubber "squishy", and most of the squishy "apple". So teach every tissue that can occur.
