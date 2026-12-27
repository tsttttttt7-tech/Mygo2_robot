# Can it reach 95 %? 72 more methods, three new constructions, and the limit

**Short answer: no, not honestly with these 13 recordings.** The best is still VACT: 79.6 % if it may learn from other marked recordings (VACT 2), 76.1 % without any marks. I tried 72 more methods and three new constructions. None is better.

![How high can it go?](why_not_95.png)

Score = percent of the time with the right tissue, shown live (120 ms behind the needle), every layer counts the same, average of old and new recordings. The same rules as in [the report before](VACT_report_200.md).

## 1. Niche and forgotten methods

67 were programmed. 4 failed the test with artificial sounds and 1 more was too slow, so **62 are in the list**. The ten best were also tested together with VA's pop detector. That makes 72 new entries and 303 places in all ([ranking_303.csv](ranking_303.csv)). None of them gets marked examples, and none looks into the future (tested).

| Place of 303 | New method | Score | Old | New |
|---|---|---|---|---|
| 4 | Kuiper test (1960) + pops | 72.1 | 73.9 | 70.3 |
| 5 | One-class judge OCDD (2021) + pops | 71.9 | 72.7 | 71.0 |
| 6 | Extreme values SPOT (2017) + pops | 71.5 | 73.5 | 69.5 |
| 7 | Trigg's tracking signal (1964) + pops | 71.2 | 73.5 | 69.0 |
| 11 | Data depth chart (1995) + pops | 70.5 | 73.0 | 68.1 |
| 15 | Kurtosis picker (earthquakes, 2002) + pops | 70.0 | 75.0 | 65.0 |
| 42 | High-frequency content (music, 1996), best one without pops | 67.3 | 72.0 | 62.6 |

One thing is different from the first 231 methods: these were written after I had seen the new recordings. Their settings come from the old recordings only.

## 2. Three new constructions from known methods

| Try | Made of | Unheard recordings | Why it is not better |
|---|---|---|---|
| Vote | DOVER voting (2019) and evidence accumulation (2005) over the best methods | 73.1 | The methods make the same mistakes: where VACT is wrong, the other eight best methods are wrong in 65 % of the time (elsewhere 16 %). On the recordings used for choosing, the vote had 77 to 84 |
| One model | Bayesian change points, sticky Dirichlet hidden Markov model, Kalman filter, beam search. 1600 settings | 71.3 | Even its best setting, picked with the answers, gets only 75.0 |
| VACT that checks pops | A pop is a border only if the sound before and after it differs. 600 settings | 76.5 | Better on the new recordings (78.7 instead of 72.8), worse on the old ones (74.2 instead of 80.7) |

VACT with and without checked pops, under equal rules: difference -0.3 points, 90 % range -4.8 to +4.2. That is no improvement, so **the app stays as it is**.

## 3. How 95 % could be faked

- **Picking with the answers.** If I take the best one of all 2723 tries for every single recording, I get **95.4 %**. But *random borders that do not listen at all* get 90.8 % with the same trick. Such a number is worth nothing.
- **Mixing the frames.** A standard classifier (random forest) on your 8 new recordings gets **96.8 %** if 80 % of the frames are for learning and 20 % for testing, at random. Then almost every test frame has a neighbor, 10 ms away, that was learned. On a recording it never heard, the same classifier gets **75.1 %**. If a paper reports 95 % or more, look first at how learning and testing were separated.
- **Telling the answer afterwards.** Stream learning often reveals the true label after each answer. "The same as just now" then gets 99.9 % without any sound.

## 4. Where the missing 20 % are

- **Quiet borders.** In "apple and squishy" the first clear sound comes 0.95 s after the marked border, in "apple squishy 3.5" 0.4 s after it (short pops not counted). Until then, a live method can only guess.
- **Very thin layers.** Two old recordings have a layer of 0.5 s. A missed layer costs 25 to 33 points there. A perfect method that notices every border half a second late would get only 80 % on the old recordings (96 % on the new ones).
- **The apple crunches.** In 4 of the 8 new recordings there are clear pops in the middle of the apple. They sound like a border.
- **The sound itself.** A method that sees the whole recording, knows the number of layers and has perfect contact still gets only 88 %.

## 5. What would really help

1. **Move the needle evenly and without stops**, best with a motor, so that there is sound at every border.
2. **Layers of at least 2 seconds**, and the mark set exactly at the border.
3. **Teach VACT 2 with more marked recordings.** It still works live and never sees the recording it is tested on. With 2, 3, 5 and 7 lessons it had 68, 70, 80 and 81 %. The last step is small, so more of the same alone will probably not be enough.
4. **New recordings as a blind test**, because these 13 are used up now: everybody who works on them, me included, knows them.

I cannot promise 95 % even then. But it could be measured honestly.

## 6. Check it yourself

`check_it_yourself.zip` (you got it in the chat) compares all 303 methods with your own `labels.csv` files. The programs are in `study200/`: `niche.py` (the methods), `rank_more.py` (the list), `vote.py`, `beam.py`, `confirm.py` (the three constructions), `limit_*.py` (sections 3 and 4).
