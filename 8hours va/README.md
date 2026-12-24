# 8hours VA – live tissue clustering for needle insertion

VA listens to a needle through its piezo sensor and shows, while the needle
moves, **which tissue it is in**:

- the live signal is drawn in the **color of the tissue** it came from,
- below it runs the live **Morse wavelet** picture on the same time axis,
- the live **sound** plays in sync: the right edge of both plots is exactly what
  you are hearing.

The clustering is **unsupervised**. Nothing is trained and no tissue is known in
advance: the platform finds out by itself how many tissues there are and calls
them Tissue 1, Tissue 2, … in the order in which it meets them.

![The window](docs/screenshot.png)

**Contents:** [1 Quick start](#1-quick-start) ·
[2 The window](#2-the-window) ·
[3 How the code works](#3-how-the-code-works) ·
[4 Methods and their parameters](#4-the-methods-and-their-parameters) ·
[5 What to change when…](#5-what-to-change-when) ·
[6 How good is it?](#6-how-good-is-it) ·
[7 Saved files](#7-saved-files) ·
[8 Changing the code](#8-changing-the-code) ·
[9 Sources](#9-sources)

---

## 1 Quick start

### The needle board (once)

The board is an ESP32-S3 with the sketch `needle_usb_v6.ino`. It sends the
sensor signal through the **USB cable** (no Bluetooth).

| Arduino IDE setting | Value |
|---|---|
| Boards package | "esp32 by Espressif", version 3.x |
| Board | ESP32S3 Dev Module |
| USB CDC On Boot | **Enabled** |
| Flash size / PSRAM | 4 MB / Disabled |

| Wire | From | To |
|---|---|---|
| Power | 3V3 on the board | +3.3V on the amplifier |
| Ground | GND | GND |
| Signal | amplifier OUT | GPIO1 |

Close the Arduino **Serial Monitor** before you start VA: only one program can
use the port.

### The computer (once)

Python 3.9 or newer; tested with **Python 3.14**. In this folder:

```bash
# Windows
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# Mac / Linux
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Make `.venv` new on every computer and for every Python version; a copied one does
not work. After that, wherever this file says `python main.py`, use
`.venv\Scripts\python main.py` (Windows) or `.venv/bin/python main.py` (Mac/Linux).

In PyCharm: *Settings → Project → Python Interpreter* → choose the one in
`.venv`.

### Every time

```bash
python main.py
```

1. Plug in the board. VA finds it by itself.
2. **Hold the needle still in the air for about one second.** VA learns what
   "quiet" sounds like.
3. Insert. The signal takes on the color of Tissue 1. Another tissue gets the
   next color.
4. Leave **short pauses** (about half a second) between insertions. At each
   pause all insertions so far are compared again, and early mistakes are
   repaired.
5. Press **Audio: OFF** to hear the needle live. Use headphones: a loudspeaker
   next to the needle would be picked up by the sensor.

### Without the needle

```bash
python main.py demo/needle_demo.wav    # try it: zucchini and chicken, 15 seconds
python main.py recording.wav           # replay any recording as if it were live
```

In the demo everything is Tissue 1 at first. After the second chicken insertion
(at about 11 s) VA is sure that there are two tissues, and repaints the earlier
one. That is the "second look" from [section 4.6](#46-tissue-clustering).

To test the USB part without the board (Mac/Linux only), this command pretends
to be the board:

```bash
python tests/fake_board.py demo/needle_demo.wav
```

It prints a port name. Put it into `USB_PORT` in `config.py` and start `main.py`
in another terminal.

---

## 2 The window

| Control | What it does |
|---|---|
| **Port list / Connect** | "Find the board by itself" is right in most cases. The colored dot shows the state: green = data is coming in, yellow = waiting, red = a problem (the text says which) |
| **Audio** and volume | The live sound. The volume changes only what you hear, never the analysis or the saved files |
| **Wavelet** | Shows or hides the wavelet picture |
| **Freeze** | Holds the picture to look at it closely. The analysis goes on in the background |
| **Replay a WAV…** | Plays a recording through the platform as if the needle were sending it |
| **Record / Save to folder…** | See [section 7](#7-saved-files) |
| **Tissue now** | The tissue at the right edge of the plots – what you are hearing |
| **Found so far** | Every tissue with the number of insertions and the seconds spent in it. Also the color legend |
| **Fewer tissues ↔ More tissues** | How different two sounds must be to count as two tissues. Everything heard so far is regrouped at once, so you can simply try |
| **Clear contact ↔ Faint contact, too** | How faint a contact may be. Left: moving the needle in the air stays "quiet". Right: very soft tissue is heard, too. Works from now on |
| **Find layers inside one insertion** | On: the tissue may change while the needle goes deeper (peel → pulp). Off: every insertion gets exactly one tissue |
| **New session** | Forgets all tissues and starts numbering from 1 |
| **Re-learn quiet** | Hold the needle still in the air and press this if silence is shown as a tissue. The tissues are kept |
| **BOOT button** on the board | Sets a mark: a white line in both plots. Marks are saved, too |
| **Mouse over the plots** | Shows time, tissue, frequency and level at that point |

---

## 3 How the code works

### The way of the signal

![Pipeline](docs/pipeline.png)

```
needle (USB) ──> usb_needle.py ──┐
                 hum_filter.py   │                    ┌─> audio_io.py         what you hear
                                 ├─> signal_store.py ─┼─> tissue_worker.py    which tissue
WAV file ──────> replay.py ──────┘   one shared copy, ├─> wavelet_worker.py   wavelet picture
                                     numbered samples └─> timeline_view.py    what you see
```

**One shared, numbered signal.** The needle writes every sample into one store,
and each sample has a number. Sound, plots, wavelet and tissue labels never keep
their own copy; they ask for samples by number. That is why they cannot drift
apart.

**One "now".** The sample that is leaving the speaker at this moment is "now",
and it is the right edge of both plots. With the sound off, a smooth clock takes
over.

**A fixed delay of 120 ms.** Everything is shown 120 ms after it happened. The
wavelet needs about 51 ms of "future" for its low frequencies, and the
clustering uses the rest to correct itself before you see the label.

**Threads.** The needle, the wavelet and the clustering each run in their own
thread. The window only draws, 30 times per second.

### The files

| File | What is in it |
|---|---|
| `main.py` | Creates all parts and connects them. Start here |
| `config.py` | **Every setting**, with a comment |
| `usb_needle.py` | Needle board: finds the port, reads the data, converts it to millivolts, fills lost data |
| `hum_filter.py` | Removes 50/60 Hz mains hum |
| `replay.py` | Plays a WAV file as if it were live |
| `signal_store.py` | The shared numbered signal, and "now" |
| `audio_io.py` | Live sound, locked to the plots |
| `tissue_features.py` | Clustering step 1: sound → 26 numbers every 10 ms |
| `tissue_tracker.py` | Clustering step 2: quiet or contact, and which tissue |
| `tissue_groups.py` | Clustering step 3: the "second look" at every pause |
| `tissue_worker.py` | Runs the clustering in the background |
| `wavelet_math.py` | The Morse wavelet |
| `wavelet_worker.py` | Runs the wavelet in the background |
| `timeline_view.py` | Draws the signal and the wavelet |
| `main_window.py`, `sensor_panel.py`, `tissue_panel.py` | Window, buttons, tissue list |
| `save_system.py` | Record and Save |
| `style.py` | Colors and fonts |
| `tests/` | Automatic tests, and the pretend needle board |

---

## 4 The methods and their parameters

All values live in **`config.py`**. Change a value, save, start the app again.
The **Standard** column is the value it comes with, so you can always go back.

### 4.1 Needle sensor (USB cable)

The board measures 80,000 times per second and sends packets of 5 ms. VA turns
the raw numbers into millivolts with the calibration the board reports, fills
lost packets with a straight line, halves the rate to 40 kHz (after a low-pass
filter), and removes the constant voltage.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `USB_PORT` | `None` | Port of the board | `None` = found automatically. Otherwise `"COM5"` (Windows) or `"/dev/cu.usbmodem1101"` (Mac) |
| `USB_AUTOCONNECT` | `True` | Connect when the app opens | `False` = only when you press Connect |
| `USB_SAMPLE_RATE` | `80000` | Samples per second from the board | Must equal `FS` in the `.ino` |
| `USB_DECIMATE` | `2` | Keep every 2nd sample | The result is the platform rate `SAMPLE_RATE` (calculated): 80,000 / 2 = 40,000 |
| `USB_FULL_SCALE_MV` | `1500` | Signal that is drawn as ±1.0 | Only the scale of the axis. Smaller = signal looks bigger |
| `USB_HIGHPASS_HZ` | `20` | Removes everything below this | Higher (50) if the line wanders up and down |

### 4.2 Hum filter

Mains hum repeats itself 50 times per second; needle sound does not. The filter
learns one period of the hum while it is quiet and subtracts it. It follows
changes of the exact frequency and of the hum's strength (which often jumps when
the needle touches something).

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `MAINS_HZ` | `50` | Mains frequency | `60` in the Americas. `None` = no hum filter |

Finer values are at the top of the class in `hum_filter.py`:

| Parameter | Standard | What it is |
|---|---|---|
| `OVERTONES` | `20` | Hum is removed up to this multiple (20 × 50 = 1000 Hz) |
| `MEMORY_SEC` | `1.0` | How long the past counts when the hum is learned |
| `MAX_OFFSET` | `0.02` | The real frequency may differ from the nominal one by 2 % |

### 4.3 Time axis and synchronisation

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `VIEW_SEC` | `8` | Seconds visible | 4 = more detail, 15 = more overview |
| `VIEW_DELAY_MS` | `120` | Everything is shown this long after it happened | Lower (80) = more direct, but the low end of the wavelet comes late and labels are corrected on screen more often |
| `SCREEN_HZ` | `30` | Redraws per second | 20 on a slow computer |
| `VIEW_MIN_RANGE` | `0.02` | The amplitude axis never zooms in closer than this | Lower to see very faint signals |
| `STORE_SEC` | `60` | Past kept in memory | Must be longer than `VIEW_SEC` |

### 4.4 Sound

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `OUTPUT_DEVICE` | `None` | Loudspeaker | `None` = the computer's standard. Or a name from the list that `main.py` prints at the start |
| `AUDIO_GAIN_DB` | `12` | Start position of the volume slider | – |
| `AUDIO_BLOCK` | `512` | Samples per block | Crackling sound: 1024 or 2048 |
| `AUDIO_RESYNC_MS` | `80` | Largest mismatch between sound and picture before the sound jumps into place | – |
| `AUDIO_MAX_STEER` | `0.05` | Largest change of playback speed used to stay in step (5 %) | – |

### 4.5 Wavelet picture

A Morse wavelet transform, computed column by column while the sound arrives. It
gives the same numbers as the transform of the complete recording (99.9 % of the
picture within 0.1 dB).

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `WAVELET_ON` | `True` | Shown at the start | – |
| `WAVELET_GAMMA` | `3` | Shape of the wavelet | 3 is the most symmetric; leave it |
| `WAVELET_BETA` | `20` | Length of the wavelet | Higher (40) = sharper in frequency, blurrier in time. Lower (10) = the opposite |
| `WAVELET_VPO` | `10` | Picture rows per octave | Higher = finer, more computing |
| `WAVELET_FREQ_LIMITS` | `(80, 12000)` | Lowest and highest frequency | A lower limit needs a longer look into the future |
| `WAVELET_COL_MS` | `5` | Width of a column | Smaller = finer in time, more computing |
| `WAVELET_SUB` | `4` | Points averaged per column | More = short pops are never missed |
| `WAVELET_SUPPORT` | `0.6` | Cuts the faint ends of the longest wavelets | 1.0 = nothing cut, but then `VIEW_DELAY_MS` must be higher |
| `WAVELET_DB_FLOOR` | `60` | Range of the colors (dB) | Lower (40) = more contrast. Higher (80) = faint sounds become visible |
| `WAVELET_FADE_DB_S` | `6` | How fast the brightness recovers after a loud event | – |
| `WAVELET_MIN_TOP_DB` | `-50` | The brightest color never stands for less than this | Lower if weak signals look too dark |
| `WAVELET_CMAP` | `"jet"` | Color map | Any matplotlib name: `"turbo"`, `"viridis"`, … |

### 4.6 Tissue clustering

This is the heart of the platform. Every 10 ms it goes through these steps:

1. **Sound → 26 numbers.** How loud is each of 26 frequency bands?
2. **Quiet or contact?** VA knows how loud each region of the spectrum is when
   nothing touches, and how much it flickers. If *some* region stands out clearly
   enough, for several frames, the needle is in contact. Which region does not
   matter, because that depends on the tissue. The sound is averaged over about
   70 ms for this, because a longer average flickers less, so fainter tissue can
   be told from quiet.
3. **Which tissue?** The average sound of this insertion so far is compared with
   all known tissues and with "this is a new one". The best match is shown and
   checked again every 10 ms.
4. **New layer?** If the sound before and after some moment differs too much for
   one tissue, a new layer starts there.
5. **Second look.** When the insertion ends, *all* insertions so far are grouped
   again from scratch. Early mistakes are repaired; numbers on screen are kept.

"Quiet" repairs itself in two cases: if it gets clearly quieter than "quiet"
(the needle was touching when the app started), and if there is a louder sound in
which nothing at all changes for 3 seconds (a fan or a motor was switched on, or
a steady electrical tone). A needle in tissue always changes something.

**The two sliders matter most:** *Fewer ↔ More tissues* for how many tissues
there are, and *Clear ↔ Faint contact* for what counts as contact at all. Try
them first; most parameters below never need to be touched.

**General**

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_MAX` | `8` | Most tissues in one session | 1–8. Set it to 2 if you know there are only two |
| `TISSUE_SENSITIVITY` | `0` | Start position of the slider "Fewer ↔ More tissues" | −3 = far fewer tissues, +3 = far more |
| `CONTACT_SENSITIVITY` | `0` | Start position of the slider "Clear ↔ Faint contact" | −3 = only very clear contact, +3 = very faint contact, too |

**5a – sound → numbers** (`tissue_features.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_FRAME_MS` | `10` | One decision every 10 ms | – |
| `TISSUE_WINDOW_MS` | `32` | Sound used for one decision | Longer = steadier numbers, later reaction |
| `TISSUE_BANDS` | `26` | Number of frequency bands | – |
| `TISSUE_FREQ_LIMITS` | `(80, 12000)` | Lowest and highest band (Hz) | Narrow it if a disturbance sits at one end |
| `TISSUE_HIGHPASS_HZ` | `75` | Hand movement and cable rumble below this are ignored | Higher (150) if moving the cable shows up as contact |
| `TISSUE_FLOOR_DB` | `-75` | Fainter sounds never count | Only matters when a very clean recording is replayed; the needle board's own noise is louder |

**5b – quiet or contact?** (`tissue_tracker.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `QUIET_LEARN_MS` | `350` | Time to learn quiet at the start | Longer (1000) if your hand is restless |
| `QUIET_MARGIN_DB` | `9` | Some region must be at least this much louder than quiet | Contact missed: 7. False contact: 11. The slider changes this and the next line together |
| `CONTACT_TIMES` | `2.5` | … and this many times its usual flicker | Same direction as above: 2 / 3.2 |
| `CONTACT_AVERAGE_MS` | `70` | The sound is averaged over about this long before it is compared with quiet | Longer (100) = fainter tissue, later reaction. Shorter (40) = the opposite |
| `CONTACT_FALL_DB` | `3` | The average never stays more than this above the newest sound | – |
| `CONTACT_END_MS` | `30` | The averaging makes the end of a contact look this much too late; it is moved back | Change it together with `CONTACT_AVERAGE_MS` |
| `CONTACT_SHARE` | `0.4` | After the first insertions: contact must stand out by this share of what insertions usually do | Faint tissue next to a loud one is missed: 0.25. Moving in the air is still shown as tissue: 0.5. `0` = off |
| `CONTACT_MARGIN_MAX_DB` | `15` | … but never by more than this | – |
| `CONTACT_VOTES` | `8` | Votes needed to switch between quiet and contact | Lower (5) = faster, higher (12) = fewer false alarms |
| `CONTACT_VOTE_LIMIT` | `2.5` | Most votes one frame can give | 8 / 2.5 ≈ 4 frames: a single knock cannot decide |
| `QUIET_MIN_FLICKER_DB` | `1.5` | Quiet is never taken to be steadier than this | – |
| `QUIET_ADAPT` | `0.02` | How fast quiet follows when it gets quieter (share per 10 ms) | – |
| `QUIET_ADAPT_UP` | `0.005` | … and when it gets louder | Background gets louder during a session and is shown as tissue: 0.015. Very slow insertions are missed: 0.0025 |
| `QUIET_ADAPT_NEAR` | `0.1` | Just below the contact threshold only this share of `QUIET_ADAPT_UP` is left | `1` = always the full speed |
| `QUIET_FLICKER_ADAPT` | `0.003` | How fast its flicker follows | – |
| `QUIET_LOWER_DB`, `QUIET_LOWER_MS` | `3`, `200` | This much quieter than "quiet", for this long: learn quiet again | – |
| `QUIET_EVEN`, `QUIET_EVEN_DB`, `QUIET_EVEN_SEC` | `1.25`, `2`, `3` | A machine is a sound that flickers no more than this (1 = steady noise) and in which nothing rises or falls by more than this (dB), for this long (s). It becomes the new quiet | A very slow, even insertion is taken for a machine: `QUIET_EVEN = 0` switches this off |

**5c – which tissue?** (`tissue_tracker.py`, `tissue_groups.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_NEW` | `0.3` | Readiness to call something a new tissue | One tissue is split in two: 0.1. Two tissues share a number: 0.5–1.5 |
| `TISSUE_EVIDENCE` | `0.19` | How much one frame counts | Higher = decides sooner, more mistakes |
| `TISSUE_HOLD` | `0.8` | Advantage of the tissue already shown | Higher if the label flips back and forth |
| `TISSUE_SKIP_MS` | `20` | The first touch is left out | Longer (50) if touching the surface always sounds different |
| `TISSUE_MIN_MS` | `250` | A shorter contact cannot start a new tissue | Lower (150) for very quick insertions |
| `TISSUE_MIN_MATCH_MS` | `100` | A shorter contact is not shown at all | – |
| `TISSUE_MEMORY` | `60` | Insertions looked at again at each pause | – |

**5d – new layer inside one insertion?** (`tissue_tracker.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_FIND_LAYERS` | `True` | Look for layers | `False`, or the check box in the window, if every insertion is one tissue |
| `TISSUE_NEW_LAYER_PROOF` | `18` | Proof needed for a new layer | Insertions are cut in two for no reason: 25. Layers are missed: 12 |
| `TISSUE_CHANGE_INSIDE` | `1.3` | How much the sound may change with depth inside one layer | – |
| `TISSUE_MIN_LAYER_MS` | `300` | Shortest layer | – |

**5e – what counts as "different"?** (`tissue_tracker.py`, `_build_metric`)

Two sounds are two tissues if they differ by *more* than one tissue varies by
itself. These numbers describe both sides.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_DIFFERENCE` | `3.2` | Expected distance between two tissues (dB) | – |
| `TISSUE_VARIATION` | `2.5` | Expected change of one tissue between insertions (dB) | One tissue is split in two: 3–4 |
| `TISSUE_RANGE_DB` | `25` | Bands this far below the loudest count as silent | – |
| `TISSUE_LOUDNESS_WEIGHT` | `0.35` | How much plain loudness says about the tissue | 0 = only the "color" of the sound counts. Use it if you push with very different force |
| `TISSUE_BAND_WIDTH_OCT` | `2.0` | Width of the spectral differences that count (octaves) | – |
| `TISSUE_DIMS` | `7` | Independent sound properties compared | – |
| `TISSUE_PUSH_DB` | `2.0` | Usual loudness change from pushing harder or faster (dB) | By hand, one tissue still gets two numbers when you push differently: 3. A robot at constant speed: 1 |
| `TISSUE_RIDGE_DB`, `TISSUE_RIDGE_WIDTH_OCT` | `0.7`, `0.85` | The needle's own resonance moves with depth: size (dB) and width (octaves) | – |
| `TISSUE_WOBBLE_LOUDNESS_DB`, `TISSUE_WOBBLE_SHAPE_DB` | `2.7`, `2.7` | Random change from frame to frame (dB) | – |

A dash means: there is normally no reason to change it.

### 4.7 Replay

| Parameter | Standard | What it is |
|---|---|---|
| `REPLAY_PACKET_MS` | `10` | A recording is fed in in pieces of this length |

---

## 5 What to change when…

| You see | Try this, in this order |
|---|---|
| Contact is not noticed, or soft tissue is shown as "Quiet" | 1. Turn up the **amplifier gain**: contact should swing by at least 200–300 mV (±0.15 on the amplitude axis). 2. Slider to **Faint contact, too** |
| A faint tissue is missed next to a loud one | `CONTACT_SHARE = 0.25` |
| Moving the needle in the air is shown as a tissue | Slider to **Clear contact** |
| Silence is shown as a tissue | Hold the needle still and press **Re-learn quiet** |
| One tissue gets two numbers | Slider to **Fewer tissues** |
| Two tissues share one number | Slider to **More tissues** |
| Insertions are cut in two | Switch off "Find layers inside one insertion", or `TISSUE_NEW_LAYER_PROOF = 25` |
| The label changes while the needle moves | Normal in the first moments. Otherwise `TISSUE_HOLD = 2` |
| "signal too strong (clipping)" | Turn down the amplifier gain |
| "… is used by another program" | Close the Arduino Serial Monitor |
| "No data from the board" | Is `needle_usb_v6` on it? Is "USB CDC On Boot" enabled? Use a USB *data* cable |
| Lost data ("… ms lost") | Plug the board directly into the computer, without a hub |
| The sound crackles | `AUDIO_BLOCK = 1024` |
| The computer is too slow | Wavelet off, or `SCREEN_HZ = 20` |

---

## 6 How good is it?

**In short:** two clearly different materials are told apart very reliably, two
materials from the same table (zucchini and chicken) in about 9 of 10 insertions.
Similar tissues, three or more tissues, layers and very soft tissue work less
well; the sliders help a little. The real needle board, apples and oranges have
**not** been tried yet.

### How it was tested

299 test sessions (113 minutes) were joined from
[public recordings](#public-recordings-used-for-the-tests) of real insertions:
zucchini, chicken, pork and gelatine by hand, wet foam by a robot arm. They went
through a model of the needle board (its converter, noise, some hum, loudest
moments at 400 mV) and then through the app's own code. The recordings had not
been used before, and all settings were fixed before the test.

| Column | Meaning |
|---|---|
| **Insertions** | Insertions that have the right color in the end, after the last pause |
| **Live** | Contact time that had the right color the moment it appeared on screen |
| **Quiet** | Time without contact (waiting, moving through the air) shown as quiet |
| **Number** | Sessions in which exactly the right number of tissues was found |

### Results

| Situation | Sessions | Insertions | Live | Quiet | Number |
|---|---|---|---|---|---|
| Two clearly different materials ¹ | 77 | **99 %** | 88 % | 93 % | **100 %** |
| Two materials of any kind, each push up to 6 dB louder or softer | 45 | 90 % | 79 % | 93 % | 91 % |
| Zucchini and chicken, same day and setup | 7 | 87 % | 80 % | 82 % | 71 % |
| Two kinds of pork (loin, liver, fat) | 21 | 66 % | 64 % | 98 % | 67 % |
| One material, 6 insertions | 24 | 95 % | 90 % | 88 % | 79 % |
| One material, 12 insertions | 18 | 88 % | 86 % | 92 % | 67 % |
| One material, each push up to 6 dB louder or softer | 24 | 82 % | 79 % | 86 % | 54 % |
| Three materials | 20 | 73 % | 61 % | 96 % | 25 % |
| Two layers inside one insertion | 8 | 56 % | 50 % | 77 % | 25 % |
| Another sensor type: one material | 10 | 97 % | 96 % | 79 % | 90 % |
| Another sensor type: zucchini and chicken | 11 | 49 % | 61 % | 78 % | 0 % |
| Materials inside gelatine | 34 | 35 % | 35 % | 85 % | 18 % |
| **All** | **299** | **81 %** | **75 %** | **90 %** | **68 %** |

¹ All of these pairs were recorded on different days, some in different labs. That
makes them easier to tell apart, so this line is a little too good. **Zucchini and
chicken is the fairest line for "two fruits on one table".**

### Compared with other live methods

Same sessions, same score. The published methods are own implementations after the
papers in section 9; they use the same 26 numbers and were tuned on the same older
recordings as VA. A delay of up to 0.4 s was not counted against any other method.

| Method | Two clearly different: insertions / number | All: insertions | Live | Quiet | Number |
|---|---|---|---|---|---|
| **VA** | **99 % / 100 %** | **81 %** | **75 %** | 90 % | **68 %** |
| Earlier classifier (`record_analyze_v1.py`) | 78 % / 12 % | 74 % | 66 % | 11 % | 14 % |
| Hidden Markov model | 90 % / 38 % | 76 % | 68 % | 90 % | 37 % |
| Online k-means | 90 % / 14 % | 74 % | 66 % | 90 % | 25 % |
| Change points + clustering | 91 % / 23 % | 74 % | 66 % | 87 % | 29 % |
| Hidden Markov model, *told* the right number | 78 % / – | 77 % | 71 % | 71 % | – |
| Online k-means, *told* the right number | 75 % / – | 72 % | 62 % | 82 % | – |

VA is the best in total and for different materials, but **not everywhere**. In
these situations some other method had more insertions right (not always the same
one):

| Situation | VA | Best other method |
|---|---|---|
| Two layers inside one insertion | 56 % | 84 % – Markov model, told the number |
| Materials inside gelatine | 35 % | 63 % – Markov model, told the number |
| Another sensor type: zucchini and chicken | 49 % | 76 % – earlier classifier |
| One material, push varies | 82 % | 94 % – Markov model |
| Two kinds of pork | 66 % | 76 % – k-means, told the number |
| One material, 12 insertions | 88 % | 94 % – Markov model, told the number |
| Three materials | 73 % | 79 % – k-means |
| One material, 6 insertions | 95 % | 99 % – Markov model |

The earlier classifier shows some tissue almost all the time (quiet is right in
only 11 %); that is why it finds some very soft contacts that VA misses.

### Speed

- Everything on screen is 120 ms old. In 9 of 10 insertions the contact is colored
  by then, and a tissue that was met before has its right number within another
  10 ms.
- A *new* tissue gets its own color at its first insertion in 3 of 4 cases, at the
  second in 9 of 10. Earlier insertions are repainted at the next pause.
- The clustering needs about 0.5 ms for 10 ms of sound (5 % of one processor core
  of a 2019 laptop, Intel i5-8279U). The earlier classifier needs 1.3 ms.

### What the sliders do

Insertions / right number. The slider runs from −3 (far left) to +3 (far right).
Measured afterwards on the same sessions; the standard was not chosen from these
tables.

| Fewer ↔ More tissues | One material | Two clearly different or zucchini + chicken | Two kinds of pork | Three materials |
|---|---|---|---|---|
| −2 | 98 % / **95 %** | 96 % / 93 % | 54 % / 24 % | 67 % / 5 % |
| −1 | 96 % / 86 % | 97 % / 96 % | 63 % / 52 % | 67 % / 5 % |
| **0** | 92 % / 74 % | 98 % / **98 %** | 66 % / 67 % | 73 % / 25 % |
| +1 | 88 % / 57 % | 98 % / 93 % | 71 % / **95 %** | 83 % / **60 %** |
| +2 | 84 % / 38 % | 98 % / 80 % | 72 % / 76 % | 86 % / 50 % |

| Clear ↔ Faint contact | Quiet shown as quiet | One material | Two clearly different or zucchini + chicken | Gelatine and one or two materials |
|---|---|---|---|---|
| −2 | 99 % | 73 % / 81 % | 72 % / 81 % | 14 % / 4 % |
| −1 | 97 % | 82 % / 79 % | 92 % / 100 % | 27 % / 15 % |
| **0** | 91 % | 92 % / 74 % | 98 % / 98 % | 35 % / 23 % |
| +1 | 83 % | 92 % / 67 % | 99 % / 95 % | 46 % / 19 % |
| +2 | 75 % | 91 % / 50 % | 98 % / 92 % | 46 % / 23 % |

**So:** testing a single material → *Fewer tissues*. Three materials or similar
tissues → one step to *More tissues*. Very soft tissue → *Faint contact, too*.

### Hard conditions

Two different materials, 24 sessions per line (so one session is 4 % in the last
column).

| Condition | Insertions | Quiet | Number |
|---|---|---|---|
| Normal (400 mV, some hum) | 96 % | 92 % | 96 % |
| Strong signal without hum (800 mV) | 98 % | 92 % | 92 % |
| Weak signal: 200 mV | 97 % | 94 % | 96 % |
| 100 mV | 94 % | 93 % | 96 % |
| 50 mV | 84 % | 94 % | 83 % |
| Strong hum (60 mV, three times that while touching) | 98 % | 91 % | 100 % |
| Noisy amplifier (3 mV) | 94 % | 94 % | 92 % |
| 10 knocks per session | 98 % | 93 % | 96 % |
| 2 % of the data lost | 96 % | 94 % | 92 % |
| Each push up to 6 dB louder or softer | 95 % | 93 % | 100 % |

### Limits

- **Not tried yet:** the real board (only an exact copy of its protocol), and
  apples or oranges (no public recordings exist). An orange may well get more than
  one color: peel, white and flesh. If it should be one, switch off "Find layers
  inside one insertion".
- **A robot whose motor is as loud as the tissue:** in 36 recordings the tissue was
  only 1–3 dB louder than the motor, and VA showed 10 % of the contact. The
  *Faint contact* slider hardly helps (22 %). With a quieter robot (the wet foam)
  it works.
- **One material alone is split in two** in about a quarter of the sessions.
- **Handling noise** and pulling the needle out can be shown as a tissue. If such a
  sound comes early in a session, it can even make two similar tissues share one
  number: slider to *Clear contact*, then "New session".
- **A steady tone** that starts with the contact and lasts 3 seconds is taken for a
  machine and shown as quiet from then on.
- The hum filter also takes away part of the tissue sound right at the multiples of
  50 Hz (about 7 dB).

### How the present version came about

After each test the program was improved and then tested again with *new*
recordings. The mix of materials was not the same each time.

| Test | Sessions | What had changed | Two materials: insertions / quiet / number |
|---|---|---|---|
| 1 | 114 | First version | 81 % / 88 % / 80 % |
| 2 | 157 | Clustering rebuilt: whole insertions are compared, second look at every pause | 91 % / 93 % / 90 % |
| 3 | 299 | Fainter contact is heard | 98 % / 88 % / 98 % ² |
| 4 | 299 | Contact a little stricter again; gentle starts and machines handled | 98 % / 92 % / 98 % ² |

² Without the pairs of pork, which tests 1 and 2 include.

On the sessions of test 4, the versions of tests 2 and 3 are as good *on average*
(insertions 80 % and 82 %, number 69 % and 67 %). The later changes help in
special cases: gentle starts, fans, less false contact in the air.

After test 4 one bug was fixed (a steady tone could erase a real insertion). On the
same 299 sessions the result is identical in 298.

**Already tried, and not better:** learning during the session how much one tissue
varies · a lower threshold for a contact that is already running · more proof for
the second tissue · tuning all similarity values (helps only the materials it was
tuned on) · subtracting the background spectrum · contact thresholds below 9 dB
(false contact in the air) · weighting the common center by the length of the
insertions, or using the median · removing early faint contacts once the threshold
has risen.

---

## 7 Saved files

**Record** starts, **Stop** ends, **Save to folder…** writes a folder
`8hours_va_<date>_<time>`:

| File | Content |
|---|---|
| `signal.wav`, `signal.npy` | The signal. The WAV can be replayed in the app |
| `tissues.csv` | Start, end, duration and tissue of every stretch |
| `marks.csv` | Times of the BOOT-button marks, if there are any |
| `raw_adc.npy` | The untouched numbers from the board at 80 kHz (not for replays) |
| `timeline.png` | What you saw: signal in tissue colors above the wavelet |
| `scalogram.png`, `scalogram.csv` | The wavelet picture and its numbers |
| `fft.png`, `fft.csv` | Average spectrum |

---

## 8 Changing the code

**Run the tests after every change** (about one minute):

```bash
python -m pytest tests
```

| You want to… | Look here |
|---|---|
| use another clustering method | `TissueTracker` in `tissue_tracker.py`. `step()` gets the 26 band levels of one frame, and `labels` is the result: −1 unknown, 0 quiet, 1… tissue. Nothing else needs to change |
| use other sound features | `FeatureExtractor.process()` in `tissue_features.py` |
| read another sensor | Write a class like `NeedleUsb` that calls `store.write(samples, name)` with values between −1 and 1 at 40 kHz |
| add another live plot | `timeline_view.py`; ask `store.read(a, b)` for samples and `tissue.labels_at(samples)` for tissues |
| change colors | `style.py` |

Three rules keep everything in sync:

1. Talk about the signal only by **sample number**.
2. Never keep your own copy of the live signal; read it from the store.
3. Never compute anything slow in the window's thread.

---

## 9 Sources

### From the provided papers

| Paper | What VA took from it |
|---|---|
| Heryan et al. 2025, [Exploratory analysis and framework for tissue classification based on vibroacoustic signals from needle–tissue interaction](https://doi.org/10.1007/s11548-025-03491-1) | A needle in animal tissue is the case closest to ours. The time–frequency picture carries the tissue information. Their networks need training, VA does not |
| Urrutia et al. 2023, [Clustering methods for vibro-acoustic sensing features](https://doi.org/10.3390/s23239297), and 2025, [Exploring deep clustering methods in vibro-acoustic sensing](https://doi.org/10.1109/ACCESS.2025.3566280) | The *shape* of the spectrum separates tissues, even without training. Both methods look at a finished recording (UMAP needs all of it), so VA compares the shape in a way that works from the first moment |
| Urrutia et al. 2025, [Needle puncture detection using vibroacoustic sensing in layered phantoms](https://doi.org/10.1515/cdbme-2025-0329) | Entering another layer changes the sound: "new layer" |
| Seibold et al. 2021, [Real-time acoustic sensing and artificial intelligence for error prevention in orthopedic surgery](https://doi.org/10.1038/s41598-021-83506-4) | A live answer within about 140 ms is useful in practice. VA shows everything after 120 ms |

### Methods from other fields

"Which tissue is the needle in?" is the same question as "who is speaking now?"
in a meeting: live, an unknown number of speakers, nobody known beforehand. VA
follows the way live *speaker diarization* solves it.

| Source | What VA took from it |
|---|---|
| Live speaker diarization: [Coria et al. 2021](https://arxiv.org/pdf/2109.06483v1.pdf), [online VBx, 2022](https://www.isca-archive.org/interspeech_2022/yue22b_interspeech.pdf) | Decide at once, group everything again later, keep the numbers on screen |
| [Karra & McCree 2021](https://arxiv.org/abs/2104.02469) | Measure a difference relative to what varies anyway inside one class; start from the data, not from a given number of classes |
| Page 1954, [Continuous inspection schemes](https://doi.org/10.1093/biomet/41.1-2.100) (CUSUM) | Collect votes until one side has clearly won |
| Lilly & Olhede 2012, [Generalized Morse wavelets](https://arxiv.org/pdf/1203.3380) | The wavelet picture |

### Published live methods VA was compared with

| Method | Source |
|---|---|
| Hidden Markov model that learns while it runs | [Cappé, online EM](https://arxiv.org/pdf/0908.2359); [Bietti et al., code](https://github.com/abietti/online_hmm); [sticky HDP-HMM](https://arxiv.org/pdf/0905.2592); [streaming HMM](https://arxiv.org/html/2604.09208v1) |
| Online k-means | The usual textbook method, with a rule for new clusters |
| Change points (CUSUM) + clustering of the pieces | Page 1954 (above); overview of such methods: [TSB-SEG](https://arxiv.org/pdf/2611.03039) |

No published *unsupervised* live method for needle sounds turned up in the
search. Live work on needles so far uses trained networks, for example
[for biopsy needles](https://arxiv.org/pdf/2409.04761).

### Public recordings used for the tests

| Recordings | Licence |
|---|---|
| [VibroNav](https://huggingface.co/VibroNav): needle into zucchini, chicken, pork loin, pork liver, pork fat and gelatine | CC BY-NC 4.0 (not for commercial use) |
| [Wet foam](https://huggingface.co/datasets/Martiii3/NeedleInsertionVibroacousticDataset) | CC BY 4.0 |

VA contains no training data; the recordings were only used to choose the
standard values and to measure the results in section 6. The demo file and the
picture at the top were made from VibroNav recordings (details in
`demo/ABOUT.txt`).
