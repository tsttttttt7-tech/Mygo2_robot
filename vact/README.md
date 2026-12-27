# VACT – live tissue clustering for needle insertion

**VACT** (Vibro-Acoustic Clustering of Tissue) is the VA platform with a new standard method.
It is number 1 of [200 online methods](#200-online-methods-and-a-blind-test), also on new recordings that
were opened only after everything had been fixed. VA itself is still in the app, as method 2, and everything else works
as before. Where this text says "VA", it means the platform.

VA listens to a needle through its piezo sensor, feels the force of the hand with
the same sensor, and shows, while the needle moves, **which tissue it is in**:

- the live signal is drawn in the **color of the tissue** it came from,
- below it runs the live **Morse wavelet** picture on the same time axis,
- the live **sound** plays in sync: the right edge of both plots is exactly what
  you are hearing.

The clustering is **unsupervised**. Nothing is trained and no tissue is known in
advance: the platform finds out by itself how many tissues there are and calls
them Tissue 1, Tissue 2, … in the order in which it meets them.

New in VACT 2: if you have labeled recordings, you can [teach VACT your
tissues](#teach-vact-your-tissues). Then it says their **names** from the first moment on.
Before it does that, it tests itself, and stays with the numbers if they work better.

![The window](docs/screenshot.png)

*The end of the demo with method 1, VACT: zucchini is 1, chicken is 2. The row "Desired" shows
labels that were saved with the demo. They are not the true tissues.*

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

Python 3.9 or newer; tested with Python 3.14. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

In PyCharm: *Settings → Project → Python Interpreter* → choose the one in
`.venv`.

### Every time

```bash
python main.py
```

1. Plug in the board. VA finds it by itself.
2. **Hold the needle still in the air for about one second.** VA learns what
   "quiet" sounds like. (If the needle touches something, VA waits until it is in
   the air, but not longer than 5 seconds.)
3. Insert. The signal takes on the color of Tissue 1. Another tissue gets the
   next color, also when the needle reaches it **inside the same insertion**
   (peel → pulp, cardboard → rubber).
4. Leave **short pauses** (about half a second) between insertions. At each
   pause all insertions so far are compared again, and early mistakes are
   repaired.
5. Press **Audio: OFF** to hear the needle live, and set the loudness with the **Gain**
   slider. Use headphones: a loudspeaker next to the needle would be picked up by the
   sensor.
6. In the list **Method** you can switch between four methods at any time. All
   four run all the time, so the whole picture changes its colors at once.
7. Do you know which tissue the needle is in? Then switch on **Label** and hold a number
   key: [your labels](#your-labels-the-desired-result) show how good VA really is, and
   they are what is needed to improve it.

### Without the needle

```bash
python main.py demo/needle_demo.wav    # try it: zucchini and chicken, 15 seconds
python main.py raw_adc.npy             # replay something you saved with VA
python main.py recording.wav           # ... or any other recording
```

`raw_adc.npy` is the best file to replay: it holds the untouched numbers of the
board, so all filters run again, with the settings that are in `config.py` *now*. It
is also the only one that holds the **force of the hand**. From a WAV file or
`signal.npy`, VA can only listen.

In the demo the first chicken insertion (at 3 s) is shown as Tissue 1 at first.
After the next insertion VA is sure that there are two tissues, and repaints it.
That is the "second look" from [section 4.6](#46-tissue-clustering).

To test the USB part without the board (Mac/Linux only), this command pretends
to be the board:

```bash
python tests/fake_board.py demo/needle_demo.wav
```

It prints a port name. Put it into `USB_PORT` in `config.py` and start `main.py`
in another terminal.

---

## 2 The window

The only slider is the gain of the live sound. VA sets the threshold for contact and the
number of tissues by itself ([what does the job of the other sliders](#why-there-are-no-sliders-for-the-tissues)).

| Control | What it does |
|---|---|
| **Port list / Connect** | "Find the board by itself" is right in most cases. The colored dot shows the state: green = data is coming in, yellow = waiting, red = a problem (the text says which) |
| **Method** | Which method decides about the tissues: **1 VACT** (standard), **2 VA**, **3 ROCKET picture filters** or **4 Bayesian change points**, for a second opinion ([section 4.7](#47-the-other-methods)). Switch whenever you like, also while the picture is frozen: everything gets the colors of the other method at once. The numbers belong to each method alone, so "Tissue 2" of one can be "Tissue 3" of another. The keys 1 to 4 do the same as the list, unless **Label** is on |
| **Audio** | Turns the live sound on and off |
| **Gain** | How loud the live sound is, from −20 to +50 dB. This changes only what you hear, never the analysis or the saved files |
| **Auto** | On: the gain sets itself. Faint tissue is turned up, and pops are turned down in time. As soon as you move the slider, it is yours again |
| **Denoise: …** | How the static is removed from the picture and the sound: **wavelet** (standard), **gate**, **Wiener** or **OFF** ([section 4.8](#48-denoising)). You can change it while the sound is running. The tissue colors do not depend on it |
| **Wavelet** | Shows or hides the wavelet picture |
| **Freeze** | Holds the picture to look at it closely. The analysis goes on in the background |
| **Replay a recording…** | Plays a recording (`raw_adc.npy`, `signal.npy` or a WAV file) through the platform as if the needle were sending it |
| **Record / Save to folder…** | See [section 7](#7-saved-files) |
| **Label** | On: hold a number key while the needle is in that tissue. See [below](#your-labels-the-desired-result) |
| **Tissue now** | The tissue at the right edge of the plots – what you are hearing |
| **Found so far** | Every tissue with the number of insertions and the seconds spent in it. Also the color legend |
| **Find layers inside one insertion** | On: the tissue may change while the needle goes deeper (peel → pulp). Off: every insertion gets exactly one tissue. If that is how you work, switch it off: it is more reliable then |
| **BOOT button = new layer** | Off (standard): VA finds the layers alone, and a press of the BOOT button only draws a white line. On: **you** tell where a layer begins, see [below](#you-can-tell-the-borders) |
| **New session** | Forgets all tissues and starts numbering from 1 |
| **Re-learn quiet** | Hold the needle still in the air and press this if silence is shown as a tissue. The tissues are kept |
| **BOOT button** on the board | Sets a mark: a white line in both plots. Marks are saved, and shown again in a replay |
| **Mouse over the plots** | Shows time, tissue, frequency and level at that point |

### Your labels: the desired result

![Labeling](docs/labels.png)

*Rubber, cardboard, foam, sponge. Top row: what the person says. Below: what VA has found.
The red line shows the only mistake: VA has missed the thin cardboard (T2).*

1. Press **Label: OFF**, so that it says **Label: ON**, and press **Record**.
2. **Hold a number key as long as the needle is in that tissue.** Press 1: T1 begins. Release
   it: T1 ends. In the next tissue hold 2, and so on, up to 8. In the air, hold nothing.
3. The same material always gets the same number, also in later insertions.
4. Wrong key? **Backspace** deletes the last label.
5. **Stop**, then **Save to folder…** Your labels are saved with the recording (`labels.csv`),
   and the saved picture shows them, too. When you replay the recording, they are shown again.

What you see:

- **Desired** is the row with your labels. The signal below it keeps the real clusters of the
  method that is chosen.
- A **red line** under your labels: here the method shows something else than you.
- **Agrees with you** (on the right): the share of your labeled time in which each of the three
  methods is right. It does not matter which *number* a method uses, only that the same things
  get the same number. "Tissue 2 = T3" tells which of its numbers belongs to which of yours.

Good to know:

- **Old recordings:** switch on Label, press **Replay a recording…**, and hold the keys while
  you listen. At the end VA asks whether to save the labels next to the recording. New labels
  replace saved ones from your first key press on.
- People press and release a little late. VA moves the labels back by 0.15 s
  (`LABEL_LATE_MS`, [section 4.10](#410-labels)).
- The methods **never see your labels**. VA stays unsupervised. (Leave "BOOT button = new layer"
  off while you label: it does tell VA where the borders are.)

**What the labels are good for**

```bash
python improve.py --check
```

compares the four methods on all labeled recordings in this folder (add another folder in
quotes if yours are somewhere else). And

```bash
python improve.py
```

also tries 80 other combinations of settings, and says which one agrees better with you. It
takes a few minutes and changes nothing by itself. Among 80 tries, one always looks good by
luck, so it only recommends something if it also helps on recordings that had no part in the
choice, and if luck alone would hardly ever look this good.

**How many labeled recordings are needed?** At least 10; 20 or more are much better. An
example with made-up numbers: a setting that is really 5 % better is found in 36 % of the cases
with 10 recordings, and in 95 % with 20 (if the recordings behave alike). The most useful ones
have thin layers, and neighbours that sound alike.

### Teach VACT your tissues

First check whether the recordings are good enough. This changes nothing:

```bash
python check_recordings.py "/folder/with/labeled/recordings"
```

It finds missing labels, no air at the beginning, a signal that is too weak or too strong, too few
recordings of a tissue, and a tissue that always (or never) comes first. Its limits are rules of
thumb. Then teach:

```bash
python teach.py "/folder/with/labeled/recordings"
python teach.py --names apple,squishy "folder 1" "folder 2"
python teach.py --forget
```

The recordings need labels ([see above](#your-labels-the-desired-result)), and every tissue
should be in at least three of them. Without `--names`, the names come from the name of the
folder ("apple & squishy 3": T1 = apple, T2 = squishy), if it has as many words as there are
tissues; otherwise they stay T1, T2, … (then T1 must be the same tissue in all of them).

VACT then **tests itself**: it leaves out each recording once, learns from the others, and has
to name the tissues in the one left out. This is done with 24 settings. Only if the best one
names clearly more of the time correctly than VACT can sort without help, the tissues are saved
(`vact_known.npz`) and used from the next start on. The program prints both numbers for every
recording, so you see how far you can trust it.

**Teach every tissue that can occur.** A sound far away from all known tissues is shown as
"Something new", but this does not work reliably: in the test, rubber, which was not taught, was
called "squishy".

![VACT says the names](docs/names.png)

*VACT learned from seven recordings and replays the eighth. The red bars show where it is wrong.*

What it learns holds for **this** needle, sensor and way of pushing. After a change, record and
teach again.

### You can tell the borders

Finding the exact moment at which a new layer begins is the hardest part for VA. A
person who feels the needle break through often knows it. If you switch on **BOOT button
= new layer**:

- Press BOOT when the needle enters a new layer. People press a little late; VA knows
  that and puts the border where the sound changes, close to 0.2 s before the press.
- From the first press on, only your presses are borders **in this insertion**. Borders
  that VA had found in it before are taken back.
- An insertion without a press is cut by VA, as usual.
- Which *number* a layer gets is still VA's decision, except that a layer never gets
  the number of the one just before it.
- Presses in the air, or in the first half second of a contact, are ignored.

---

## 3 How the code works

### The way of the signal

```
needle (USB) ──> usb_needle.py ────┐
                 static_filter.py  │
                 hum_filter.py     │
                 tone_filter.py    │
                                   ├─> signal_store.py ─┬─> tissue_worker.py    which tissue
recording ─────> replay.py ────────┘   one shared copy, │   (sound + force)
                 (same filters)        numbered samples └─> denoise_worker.py   less static
                                                                │
                                       signal_store.py  <───────┘
                                       same samples, ─┬─> audio_io.py         what you hear
                                       denoised       ├─> wavelet_worker.py   wavelet picture
                                                      └─> timeline_view.py    what you see
```

**One shared, numbered signal.** The needle writes every sample into one store,
and each sample has a number. Next to every sample lies the slow part of the signal,
which is the force of the hand. A second store holds the same samples, with the same
numbers, after the denoising. Sound, plots, wavelet and tissue labels never keep
their own copy; they ask for samples by number. That is why they cannot drift
apart.

**The tissue is decided before the denoising.** The clustering listens to the first
store. So a tissue never changes because you switched "Denoise" on or off.

**Four methods at the same time.** VA itself leads: it feels and hears the contact, takes
out the background, and weighs every moment. The others get all of this from it and
differ only in where they see a new layer and in which layers they call the same tissue
(`tissue_methods.py`). The list in the window only chooses whose answer is shown.

**Labels stay outside.** What a person says with the number keys (`labels.py`) is only drawn,
saved and compared (`label_score.py`). Nothing of it reaches the methods.

**One "now".** The sample that is leaving the speaker at this moment is "now",
and it is the right edge of both plots. With the sound off, a smooth clock takes
over.

**A fixed delay of about 150 ms.** Everything is shown 120 ms after it left the
denoising, which itself needs about 30 ms with the wavelet method and 15 ms with the
other two (0 with "Denoise" off). The wavelet
needs about 51 ms of "future" for its low frequencies, and the clustering uses the
rest to correct itself before you see the label.

**Threads.** The needle, the denoising, the wavelet and the clustering each run in
their own thread. The window only draws, 30 times per second.

### The files

| File | What is in it |
|---|---|
| `main.py` | Creates all parts and connects them. Start here |
| `config.py` | **Every setting**, with a comment |
| `usb_needle.py` | Needle board: finds the port, reads the data, converts it to millivolts, fills lost data, separates the sound from the slow force of the hand, marks saturated moments |
| `static_filter.py` | Removes the static that the converter on the board makes by itself |
| `hum_filter.py` | Removes 50/60 Hz mains hum |
| `tone_filter.py` | Removes the steady tones of machines (hard disk, fan, motor) |
| `replay.py` | Plays a recording as if it were live |
| `signal_store.py` | The shared numbered signal, and "now" |
| `denoise.py` | Denoising: what all three methods have in common, and the choice between them |
| `wavelet_denoise.py` | Denoising method "wavelet" |
| `spectral_gate.py` | Denoising method "gate" |
| `wiener_filter.py` | Denoising method "Wiener" |
| `denoise_worker.py` | Runs the denoising in the background |
| `audio_io.py` | Live sound, locked to the plots |
| `auto_volume.py` | "Auto": the gain that sets itself |
| `tissue_features.py` | Clustering step 1: sound → 26 numbers every 10 ms |
| `needle_force.py` | Clustering step 2: does the needle touch? Is it pushed or pulled out? |
| `break_through.py` | Clustering step 3: did the needle break through into a new layer? |
| `tissue_metric.py` | Clustering step 4: when are two sounds "different"? |
| `tissue_tracker.py` | Clustering step 5: decides every 10 ms which tissue it is |
| `tissue_groups.py` | Clustering step 6: the "second look" at every pause |
| `tissue_methods.py` | **The four methods** side by side |
| `vact.py` | **Method 1, VACT**: border finders, tissue numbers, second look |
| `known_tissues.py` | Method 1, VACT, with tissues it was taught: names, hidden Markov model, self-test |
| `teach.py` | Run by hand: teaches VACT your tissues from labeled recordings |
| `vact_known.npz` | What it was taught (only there after `teach.py`) |
| `texture_features.py` | VACT: the texture of the wavelet picture in 7 numbers |
| `vact_tables.npz` | The fixed numbers for it (directions) |
| `picture_features.py` | Method 3: what the random filters see in the wavelet picture |
| `picture_tables.npz` | The fixed numbers for it (random filters, directions) |
| `border_finders.py` | Methods 1, 3 and 4: CUSUM, and Bayesian change points |
| `layer_method.py` | Methods 1, 3 and 4: from borders to tissue numbers |
| `tissue_worker.py` | Runs the clustering in the background |
| `wavelet_math.py` | The Morse wavelet |
| `wavelet_worker.py` | Runs the wavelet in the background |
| `labels.py` | Your labels: keys that are held down, and `labels.csv` |
| `label_keys.py` | Turns the number keys into labels while "Label" is on |
| `label_score.py` | How well does a method agree with the labels? |
| `offline.py` | Runs the clustering over a whole recording, as fast as possible |
| `improve.py` | Run by hand: compares the methods on all labeled recordings, and looks for better settings |
| `timeline_view.py` | Draws the labels, the signal and the wavelet |
| `scrolling_picture.py` | Moves the wavelet picture with little work for the processor |
| `main_window.py`, `sensor_panel.py`, `tissue_panel.py` | Window, buttons, tissue list |
| `save_system.py` | Record and Save |
| `style.py` | Colors and fonts |
| `learn_steps.py` | Run by hand, once for every new board: measures the uneven steps of its converter ([section 4.1](#41-needle-sensor-usb-cable)) |
| `tests/` | Automatic tests, and the pretend needle board |

---

## 4 The methods and their parameters

All values live in **`config.py`**. Change a value, save, start the app again.
The **Standard** column is the value it comes with, so you can always go back.

### 4.1 Needle sensor (USB cable)

The board measures 80,000 times per second and sends packets of 5 ms. VA fills lost
packets with a straight line, removes the static of the converter, turns the numbers
into millivolts with the calibration the board reports, and halves the rate to 40 kHz.

**Two signals in one.** The piezo delivers the **sound** of the tissue and the **force
of the hand** at the same time. The force is slow, and in the first recordings it was 8
to 80 times bigger than the sound. So VA separates them: everything above 75 Hz goes to
the picture, to the loudspeaker and to the clustering. The slow part would drown the
crackle there, but it is not thrown away: the clustering uses it to *feel* whether the
needle touches something ([4.6](#46-tissue-clustering)).

**Static of the converter** (`static_filter.py`). Most of the hiss does not come from
the needle. The converter of the ESP32-S3 makes it: about 3000 times per second a single
sample jumps to a wrong value, and its steps are uneven, so the slowly growing force of
the hand turns into a small crackling staircase. VA corrects the steps, replaces the
jumps by a smooth line through their neighbours, and removes everything above 14 kHz.
This also works *while the needle touches*, and it helps the clustering, too.

VA also remembers the moments in which the converter was at its limit (the plot
then has a flat top or bottom). Nothing can be heard in them, so the clustering
leaves them out.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `USB_PORT` | `None` | Port of the board | `None` = found automatically. Otherwise `"COM5"` (Windows) or `"/dev/cu.usbmodem1101"` (Mac) |
| `USB_AUTOCONNECT` | `True` | Connect when the app opens | `False` = only when you press Connect |
| `USB_SAMPLE_RATE` | `80000` | Samples per second from the board | Must equal `FS` in the `.ino` |
| `USB_DECIMATE` | `2` | Keep every 2nd sample | The result is the platform rate `SAMPLE_RATE` (calculated): 80,000 / 2 = 40,000 |
| `USB_FULL_SCALE_MV` | `1500` | Signal that is drawn as ±1.0 | Only the scale of the axis. Smaller = signal looks bigger |
| `USB_HIGHPASS_HZ` | `75` | Removes everything below this from picture and sound | Lower (20) if you want to see the push of the hand. Higher (150) if a table vibration hides the crackle |
| `USB_HIGHPASS_ORDER` | `4` | How steeply (6 dB per octave for each step) | – |
| `STATIC_JUMP` | `3` | A single sample that is this many steps away from the smooth line is a mistake of the converter and is replaced | `0` = never replace. Higher (6) = only big jumps |
| `STATIC_LOUD` | `4` | … and this many times as far away as the samples around it usually are. This protects loud crackle | Higher (6) = more careful, but more static in loud passages |
| `STATIC_LOWPASS_HZ` | `14000` | Everything above is removed | Lower (10000) = less hiss, duller crackle |
| `STATIC_STEPS` | 64 numbers | Error of each step of the converter | Belongs to **one** board, see below. `None` = no correction |

**Another board?** The uneven steps are different in every chip. During the first 5
seconds VA checks whether `STATIC_STEPS` fits. If not, it goes on without them and the
status line says "steps of another board (learn_steps.py)". Everything still works,
with a little more static. To measure the new board, record about one minute with it (air,
and slow pushes into something soft and silent such as rubber), save it, and run:

```bash
python learn_steps.py "folder with the recording"
```

It prints the 64 numbers for `config.py`.

### 4.2 Hum filter

Mains hum repeats itself 50 times per second; needle sound does not. The filter
follows the strength of every overtone (50, 100, 150 … Hz) and subtracts it. Each
overtone has a small **Kalman filter** of its own, which asks after every period:
"How noisy is what I just measured, compared with how sure I already am?" In quiet
moments it believes the measurement. While the needle crackles it hardly does, so
the crackle is not mistaken for hum. If the hum jumps (it often does when the needle
touches something, because the body carries it), two periods agree with each other
but not with the estimate, and the estimate jumps, too. The exact mains frequency is
followed as well.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `MAINS_HZ` | `50` | Mains frequency | `60` in the Americas. `None` = no hum filter |

Finer values are at the top of the class in `hum_filter.py`:

| Parameter | Standard | What it is |
|---|---|---|
| `OVERTONES` | `20` | Hum is removed up to this multiple (20 × 50 = 1000 Hz) |
| `POINTS` | `512` | Points per mains period |
| `CHANGE` | `0.3` | The hum may change by this share from one period to the next. Higher = follows faster, but takes away more of the needle's sound |
| `JUMP` | `2.0` | How clearly two periods must agree against the estimate to count as a jump |
| `NOISE_FALL` | `0.25` | How fast the measured noise may fall per period (it rises at once) |
| `MAX_OFFSET` | `0.02` | The real frequency may differ from the nominal one by 2 % |

**Steady tones of machines** (`tone_filter.py`). A hard disk, a fan or a motor on the same
table shakes the material, and the needle hears it as soon as it touches. In silent
materials this can be the loudest sound of all. What gives a machine away: its tone stays
at *exactly* the same frequency, and friction never does. The detectors for gravitational
waves get rid of such lines in the same way: for every tone the filter keeps an estimate of
its size and phase, corrects it every 25 ms, and subtracts it. The sound right beside the
tone tells how much the newest measurement can be trusted, so a pop changes nothing.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TONES_HZ` | `(119.08,)` | Tones that are removed from the start (Hz) | This one was in 14 of the 16 recordings made at the first test table: a machine with 7200 turns per minute, probably a hard disk. A tone that is not there costs nothing. `()` = none |
| `TONE_FIND` | `True` | VA looks for other steady tones by itself. It needs about 3 s of contact to find one | A tissue that really whistles is removed: `False` |
| `TONE_CHANGE` | `0.05` | A tone may change by this share within 25 ms | Pops leave a short hum behind: 0.02 |

Finer values are at the top of the class `ToneFilter`:

| Parameter | Standard | What it is |
|---|---|---|
| `STEP_MS` | `25` | The tones are measured this often |
| `MOST` | `4` | Most tones at the same time |
| `LOW`, `HIGH` | `80`, `1900` | VA looks for tones between these frequencies (Hz) |
| `LOOK_SEC` | `2` | A peak is judged with this much sound |
| `CLEAR_DB`, `BESIDE_HZ` | `15`, `16` | It must stick out of its surroundings (pieces of the spectrum this wide) by this much |
| `TIMES`, `SAME_HZ` | `5`, `0.35` | … so many times in a row, at the same place |

### 4.3 Time axis and synchronisation

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `VIEW_SEC` | `8` | Seconds visible | 4 = more detail, 15 = more overview |
| `VIEW_DELAY_MS` | `120` | Everything is shown this long after it happened (plus 15 to 30 ms while "Denoise" is on) | Lower (80) = more direct, but the low end of the wavelet comes late and labels are corrected on screen more often |
| `SCREEN_HZ` | `30` | Redraws per second | 20 on a slow computer |
| `VIEW_MIN_RANGE` | `0.02` | The amplitude axis never zooms in closer than this | Lower to see very faint signals |
| `VIEW_SPIKES` | `0.01` | This share of the picture may stick out of the amplitude axis, so that a single pop does not squeeze everything else to a thin line | `0` = every pop fits in |
| `STORE_SEC` | `60` | Past kept in memory | Must be longer than `VIEW_SEC` |

### 4.4 Sound

The gain changes only what you hear. At first it is set by hand, with the slider.

**Auto** (`auto_volume.py`): the louder moments of the last seconds are brought to a
comfortable level. Only sounds that stick out of the background count, so nothing changes
while the needle is in the air. Because sound is played a little late, VA knows a pop
before you hear it, and turns it down in time.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `OUTPUT_DEVICE` | `None` | Loudspeaker | `None` = the computer's standard. Or a name from the list that `main.py` prints at the start |
| `AUDIO_GAIN_DB` | `30` | Position of the gain slider when the app opens (dB) | The value you always move it to |
| `AUDIO_GAIN_RANGE_DB` | `(-20, 50)` | Both ends of the slider (dB) | A very faint sensor: `(-20, 70)` |
| `AUDIO_AUTO` | `False` | Is "Auto" checked when the app opens? | `True` = the gain sets itself from the start |
| `AUDIO_LOUD_DB` | `-14` | Auto: the louder moments of a tissue are brought to this level (dB, 0 = the most a sound card can do) | Everything is too quiet: −10. Too loud: −20 |
| `AUDIO_MOST_DB` | `-8` | Auto: pops and knocks never get louder than this (dB) | Lower (−12) = softer pops |
| `AUDIO_REMEMBER_SEC` | `5` | Auto: so much sound, silence not counted, decides about the gain | Longer (10) = steadier. Shorter (2) = a new, faint tissue is turned up sooner |
| `AUDIO_RISE_DB_S` | `12` | Auto: the gain goes up at most this fast (dB per second) | Lower (6) = calmer |
| `AUDIO_STICKS_OUT_DB` | `8` | Auto: only sounds this much above the background decide (dB) | Static is turned up: 12 |
| `AUDIO_GAIN_LIMITS_DB` | `(0, 50)` | Auto: lowest and highest gain (dB) | – |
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

This is the heart of the platform. The app contains four methods. This section describes
**method 2, VA itself**, which was the best in the [first comparison](#the-big-comparison-39-live-methods).
The other three build on it, also **method 1, VACT**. They follow in
[4.7](#47-the-other-methods).

VA **feels** whether the needle touches, and **listens** to which tissue it is. Every 10 ms
it goes through these steps:

1. **Sound → 26 numbers.** How loud is each of 26 frequency bands?
2. **Contact? Feel it.** In the air the slow part of the signal stands still. In a
   material it never does, because no hand is perfectly still. This is also true for
   rubber or sponge, which make hardly any sound. The amplifier forgets a constant
   force within about 0.1 s; VA adds up what was forgotten, and so gets the force back.
3. **… or hear it.** Without the force (WAV files), and in tissue that is too soft to be
   felt, the sound decides. VA knows how loud each region of the spectrum is when nothing
   touches, and how much it flickers. If *some* region stands out clearly enough for
   some time, the needle is in contact. Which region does not matter, because that
   depends on the tissue.
4. **Take out what is always there.** Hum, amplifier noise and a vibrating table are
   in every band, no matter which tissue the needle is in. What was learned as quiet
   is subtracted from the power of each band (**spectral gating**). A band that does
   not stand out counts as silent.
5. **Which tissue?** The average sound of this insertion (or layer) so far is
   compared with all known tissues and with "this is a new one". The best match is
   shown and checked again every 10 ms. Silent moments count almost nothing: when the
   hand rests, every material is silent.
6. **New layer?** There are two signs, and their proofs are added:
   - the needle **breaks through**: first silence (the layer is only pressed), then a
     pop. For silent materials this is the only sign,
   - the **sound** before and after some moment differs too much for one tissue.

   A new layer can only begin while the needle is pushed. The short moments of touching
   down and of coming out are not layers, and many very short pieces in a row are *one*
   layer that crackles.
7. **Pulled out?** When the force falls back, the last tissue stays on screen until the
   needle is in the air. Pops on the way out are not new layers.
8. **Second look.** When the insertion ends, *all* insertions and layers so far are
   grouped again from scratch. Early mistakes are repaired; numbers on screen are
   kept. Because the needle usually meets the layers in the same order, an order that
   was seen before counts a little more.

"Quiet" repairs itself in two cases: if it gets clearly quieter than "quiet"
(the needle was touching when the app started), and if there is a louder sound in
which nothing at all changes for 10 seconds (a fan or a motor was switched on, or
a steady electrical tone).

#### Why there are no sliders for the tissues

Earlier versions had two sliders for the tissues. Each of them now has something that does
its job:

| Slider | What does its job now |
|---|---|
| Clear ↔ Faint contact | VA learns how much the force moves while the needle is in the air, and asks for five times as much (5b). It therefore fits a strong or a weak amplifier: with a force signal made 4 times weaker or 4 times stronger, contact and tissues came out the same. By sound alone it learns how loud and how restless quiet is (5c) |
| Fewer ↔ More tissues | Every tissue number has to pay for itself: a new one is only used if it explains the sound clearly better (5d), or if the needle broke through (5e). At each pause this is worked out again for all insertions |

For special cases both settings are still in `config.py`, see the next table.

**General**

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_METHOD` | `"vact"` | Method that is chosen when the app opens | `"vact"`, `"va"`, `"rocket"` or `"bayes"`. In the window you can change it at any time |
| `TISSUE_MAX` | `8` | Most tissues in one session | 1–8. Set it to 2 if you know there are only two |
| `TISSUE_SENSITIVITY` | `0` | How different two sounds must be to count as two tissues | −3 = far fewer tissues, +3 = far more. Two tissues share a number: 1 |
| `CONTACT_SENSITIVITY` | `0` | How faint a contact may be. Only for recordings without the force | −3 = only very clear contact, +3 = very faint contact, too |

The parameters have the same groups as in `config.py`.

**5a – sound → numbers** (`tissue_features.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_FRAME_MS` | `10` | One decision every 10 ms | – |
| `TISSUE_WINDOW_MS` | `32` | Sound used for one decision | Longer = steadier numbers, later reaction |
| `TISSUE_BANDS` | `26` | Number of frequency bands | – |
| `TISSUE_FREQ_LIMITS` | `(80, 12000)` | Lowest and highest band (Hz) | Narrow it if a disturbance sits at one end |
| `TISSUE_HIGHPASS_HZ` | `75` | Hand movement and cable rumble below this are ignored | Higher (150) if moving the cable shows up as contact |
| `TISSUE_FLOOR_DB` | `-75` | Fainter sounds never count | Only matters when a very clean recording is replayed; the needle board's own noise is louder |

**5b – contact: feel the needle** (`needle_force.py`)

Only the needle board delivers the force (live, or in `raw_adc.npy`). All values are in
millivolts at the converter.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `CONTACT_BY_FORCE` | `True` | The force decides about contact | `False` = only listen, as with a WAV file |
| `TOUCH_TIMES` | `5` | Contact = within `TOUCH_WINDOW_MS` the force moves this many times as much as it usually does in the air | Moving the needle in the air is shown as contact: 7. Soft contact is missed: 4 |
| `TOUCH_MV` | `20` | … but at least by this much, however calm the hand is | – |
| `TOUCH_MOST_MV` | `225` | … and more than this is never asked for. Usual: 6–55 in the air, 120–1300 in contact | – |
| `TOUCH_LEARN_MS` | `500` | The first moments, with the needle in the air, are only for learning | Longer (1000) if your hand is restless at the start |
| `TOUCH_WINDOW_MS` | `250` | Time in which the force must move | Shorter (180) = the end of a contact is seen sooner, but a very calm hand is taken for air |
| `TOUCH_DRIFT_MV` | `30` | A constant offset smaller than this is not a force | – |
| `FORCE_FORGETS_SEC` | `0.104` | The amplifier forgets a constant force: after this time 37 % of it is left | Belongs to the electronics. Another amplifier: push, hold still, and look how fast the signal comes back |
| `CONTACT_HEARD_VOTES` | `60` | Tissue too soft to be felt: a clear sound is enough, too, once it has collected so many votes (at most 2.5 per frame, so 0.24 s at least) | Loud noise in the air is shown as tissue: 150. Very soft tissue is shown too late: 40 |
| `QUIET_WAIT_SEC` | `5` | The needle touches something at the start: wait this long at most until it is in the air to learn quiet | – |
| `PUSH_MS`, `PUSH_LEAST_MV` | `120`, `100` | A new layer can only begin while the needle is pushed: on average over the last `PUSH_MS`, the slow signal must not have been further than this on the "pull" side (nor twice as far over twice that time) | Layers are missed when the hand trembles: `PUSH_LEAST_MV = 200`. New "layers" appear while you let go: 60 |
| `PULL_SHARE`, `PULL_MS` | `0.35`, `200` | The needle is being pulled out if the force stays below this share of its maximum for this long (ms) | "Coming out" is noticed too early: 0.25 |
| `PULL_LEAST_MV` | `1200` | … and only if the force was larger than this before | Lower (600) for very gentle insertions |
| `PULL_AGAIN` | `0.7` | Above this share of the maximum again: the needle was pushed in again | – |

**5c – contact: hear it** (`tissue_tracker.py`)

Used without the force, and for tissue that is too soft to be felt.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `QUIET_LEARN_MS` | `350` | Time to learn quiet at the start | Longer (1000) if your hand is restless |
| `QUIET_MARGIN_DB` | `9` | Some region must be at least this much louder than quiet | Contact missed: 7. False contact: 11. `CONTACT_SENSITIVITY` changes this and the next line together |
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
| `QUIET_EVEN`, `QUIET_EVEN_DB`, `QUIET_EVEN_SEC` | `1.25`, `2`, `10` | A machine is a sound that flickers no more than this (1 = steady noise) and in which nothing rises or falls by more than this (dB), for this long (s). It becomes the new quiet | A fan or motor is shown as tissue for too long: `QUIET_EVEN_SEC = 3`. But smooth material such as rubber can sound that even, too. `QUIET_EVEN = 0` switches this off |
| `CONTACT_HOLD_VOTES` | `0` (off) | **Slow look**, only without the force: hold on to very faint tissue such as silicone or gelatine. A second, slower test on the whole spectrum also has to say "quiet" before a contact ends | `10` = on. Three recordings of silicone and rubber (WAV files): right 76 % of the time instead of 38 %. The price: if the background noise changes, pauses are shown as tissue (46 % of them in public recordings, instead of 5 %) |
| `CONTACT_HOLD_FAINT` | `0.45` | … how faint: this many times the usual flicker of quiet | Lower (0.3) = even fainter |

**5d – which tissue?** (`tissue_tracker.py`, `tissue_groups.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_NEW` | `0.3` | Readiness to call something a new tissue | One tissue is split in two: 0.1. Two tissues share a number: 0.5–1.5 |
| `TISSUE_EVIDENCE` | `0.19` | How much one frame counts | Higher = decides sooner, more mistakes |
| `TISSUE_HOLD` | `0.8` | Advantage of the tissue already shown | Higher if the label flips back and forth |
| `TISSUE_SKIP_MS` | `20` | The first touch is left out | Longer (50) if touching the surface always sounds different |
| `TISSUE_MIN_MS` | `250` | A shorter contact cannot start a new tissue | Lower (150) for very quick insertions |
| `TISSUE_MIN_MATCH_MS` | `100` | A shorter contact is not shown at all | – |
| `TISSUE_MEMORY` | `60` | Insertions looked at again at each pause | – |
| `TISSUE_SILENT_DB`, `TISSUE_CLEAR_DB` | `3`, `10` | A moment that sticks out of the quiet by less than the first value (dB) counts almost nothing, from the second value on it counts fully. Only for contact that is felt | Very faint tissues are mixed up: 2 and 6 |
| `TISSUE_SILENT_WEIGHT` | `0.005` | What a silent moment still counts | – |
| `TISSUE_ORDER` | `4` | An order of tissues that was never seen before needs this much more proof. Only for contact that is felt | Layers wrongly get the number of an earlier one: higher (6). The same tissue gets a second number when it comes again: lower (3) |

**5e – new layer inside one insertion?** (`tissue_tracker.py`, `break_through.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_FIND_LAYERS` | `True` | Look for layers | `False`, or the check box in the window, if every insertion is one tissue |
| `TISSUE_NEW_LAYER_PROOF` | `3` | Proof needed for a new layer | Insertions are cut in two for no reason: 5. Layers are missed: 2.5 |
| `TISSUE_CHANGE_INSIDE` | `0.9` | How much the sound may change with depth inside one layer | Same direction as above: 1.3 / 0.7 |
| `TISSUE_LEARN_BLOCKS` | `30` | VA learns during the session how uneven the sound is inside the layers. In crackling layers it then takes a bigger change to be a border. What is expected (`TISSUE_CHANGE_INSIDE`) counts like so many blocks of listening | Learns faster: 10. `0` = never |
| `TISSUE_LEARN_MS`, `TISSUE_LEARN_MOST`, `TISSUE_LEARN_TIMES` | `160`, `60`, `4` | Length of such a block (ms); so many blocks are remembered (10 s of sound); a layer never counts as more than this many times as uneven as expected | – |
| `TISSUE_MIN_LAYER_MS` | `300` | Shortest layer | Longer (500) = calmer, but thin layers are missed |
| `TISSUE_EDGE_MS` | `500` | Shortest layer at the very beginning and end of an insertion. Touching down and coming out sound different, but are not layers | – |
| `TISSUE_FLICKER_PIECES`, `TISSUE_FLICKER_MS` | `5`, `650` | So many pieces in a row that are all shorter than this are one crackling layer | A layer still flickers 1-2-1-2: 3 pieces. `TISSUE_FLICKER_MS = 0` = never join |
| `LAYER_BY_BUTTON` | `False` | A press of the BOOT button is a border ([section 2](#you-can-tell-the-borders)) | `True`, or the check box in the window |
| `LAYER_PRESS_LATE_MS`, `LAYER_PRESS_ABOUT_MS` | `200`, `150` | People press this much too late, give or take this much (ms). Within that, sound and pops decide where the border is | You press later: 350 and 250 |
| `BREAK_SILENCE_MS` | `800` | Breaking through: a pop is compared with the loudest moment of this long before it. (All `BREAK_…` values count only for contact that is felt) | Quick insertions through thin layers: 500 |
| `BREAK_LEAST_DB` | `10` | A pop sticks out of the quiet by at least this much (dB) | – |
| `BREAK_JUMP_DB`, `BREAK_PER_DB` | `5`, `0.9` | … and out of what was before by more than this (dB). Every further dB gives this much proof | Every crackle starts a new tissue: 7. Break-throughs are missed: 4 |
| `BREAK_MOST` | `8` | One pop never gives more proof than this | `0` = pops do not count at all |
| `BREAK_SILENT_DB` | `25` | It was louder than this before the pop: that was no silence, so the pop counts less (nothing from 10 dB more on) | – |
| `BREAK_MIN_HZ` | `300` | Loudness is measured above this frequency | – |

**5f – what counts as "different"?** (`tissue_metric.py`)

Two sounds are two tissues if they differ by *more* than one tissue varies by
itself. These numbers describe both sides.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `TISSUE_DIFFERENCE` | `4.2` | Expected distance between two tissues (dB) | – |
| `TISSUE_VARIATION` | `3.0` | Expected change of one tissue between insertions (dB) | One tissue is split in two: 3.5–4 |
| `TISSUE_GATE_DB` | `10` | Spectral gate of the clustering: a band that is not louder than quiet is turned down by at most this (dB) | `0` = no gate |
| `TISSUE_GATE_OVER` | `1.2` | The quiet power is taken away this many times | – |
| `TISSUE_RANGE_DB` | `25` | Bands this far below the loudest count as silent | – |
| `TISSUE_LOUDNESS_WEIGHT` | `0.35` | How much plain loudness says about the tissue | 0 = only the "color" of the sound counts. Use it if you push with very different force |
| `TISSUE_BAND_WIDTH_OCT` | `2.0` | Width of the spectral differences that count (octaves) | – |
| `TISSUE_DIMS` | `7` | Independent sound properties compared | – |
| `TISSUE_PUSH_DB` | `2.0` | Usual loudness change from pushing harder or faster (dB) | By hand, one tissue still gets two numbers when you push differently: 3. A robot at constant speed: 1 |
| `TISSUE_RIDGE_DB`, `TISSUE_RIDGE_WIDTH_OCT` | `0.7`, `0.85` | The needle's own resonance moves with depth: size (dB) and width (octaves) | – |
| `TISSUE_RUMBLE_DB`, `TISSUE_RUMBLE_WIDTH_OCT` | `16`, `1.3` | The lowest bands say little about the tissue, because a vibrating table or a trembling hand changes them this much (dB). It fades out towards higher frequencies (to a third after so many octaves) | Tissues that differ only in their low sound are not told apart: 8 |
| `TISSUE_BAND_DB` | `1.0` | Every single band can be off by this much, no matter how long the sound is averaged (dB) | – |
| `TISSUE_WOBBLE_LOUDNESS_DB`, `TISSUE_WOBBLE_SHAPE_DB` | `2.7`, `2.7` | Random change from frame to frame (dB) | – |

A dash means: there is normally no reason to change it.

### 4.7 The other methods

All of them take from VA when the needle touches (5a to 5c), which part of the sound is only
background (`TISSUE_GATE_…` in 5f), and how much every moment counts (`TISSUE_SILENT_…` in 5d).
None needs training. The BOOT button, "Find layers inside one insertion", `TISSUE_MAX`,
`TISSUE_MIN_MS` and `TISSUE_MIN_MATCH_MS` count for all four. VACT is the standard. ROCKET and
the Bayesian method are here for a second opinion: of the five best of the first comparison,
they see things most differently from VA.

| Method | Where does a new layer begin? | Which tissue is it? |
|---|---|---|
| **1 VACT** | CUSUM on the texture, or a pop, or CUSUM on the color | Best match in texture among the tissues so far, or a new one. All layers are grouped again at every pause |
| **2 VA** | Likelihood ratio + pop, only while the needle is pushed | Best match in color. All layers are grouped again at every pause |
| **3 ROCKET picture filters** | CUSUM on the picture numbers, or a pop | The best match among the tissues so far, or a new one. Never changed later |
| **4 Bayesian change points** | "Since when has this layer been going on?", or a pop | As in 3, with VA's 7 numbers |

**5i – method 1: VACT** (`vact.py`, `texture_features.py`)

The 26 band levels of the last 0.4 s, side by side, are a small picture. VA asks for its colors:
which frequencies are loud? VACT asks for its **texture**: is it even, crackling, cloudy?
Haralick described this in 1973 by counting which grey levels stand next to each other. The 28
numbers that this gives are brought down to the 7 that change most between stretches of sound,
compared with how much they wobble anyway. These 7 directions are fixed numbers in
`vact_tables.npz`, made from 11 recordings **without** telling which tissue was where.

1. **Border?** The texture of the last moments stays away from the layer so far (CUSUM), or there
   is a clear pop after silence, or only the color changes. After a border everything is measured
   afresh, and for the first 0.4 s, until the picture is full of the new layer, no votes are
   collected.
2. **Which tissue?** The texture of the layer so far is compared with all known tissues and with
   "this is a new one", in every frame. The first 0.1 s of a layer counts less, because the
   picture still contains what was before. Moments in which the converter was at its limit do not
   count at all.
3. **Second look.** At every pause all layers so far are grouped again from scratch, with the
   same mathematics as VA. Early mistakes are repaired.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `VACT_SCALE` | `0.68` | How much differences count | Two tissues share a number: 1. One tissue gets two numbers: 0.5 |
| `VACT_LIMIT` | `0.9` | So far away from the layer so far (squared, in units of its usual change), votes for a border are collected | – |
| `VACT_VOTES` | `19` | Votes needed for a border | Layers are missed: half. Borders for no reason: double |
| `VACT_COLOR_LIMIT`, `VACT_COLOR_VOTES` | `0.6`, `30` | The same two for the color | With a needle this one hardly ever decides |
| `VACT_SMOOTH_MS` | `540` | "The sound now" is an average over about this long | – |
| `VACT_SETTLE_MS` | `400` | So long after a layer has begun, no votes are collected. A pop counts all the same | Not shorter than 300: the texture is an average over 0.4 s |
| `VACT_MIN_LAYER_MS` | `730` | Shortest layer | Borders for no reason: 1200 |
| `VACT_POP` | `3.2` | A pop with more proof than this is a border by itself (the proof: `BREAK_…` in 5e) | Layers are missed: 2. Borders for no reason: 6. 99 = never |
| `VACT_NEW` | `2.1` | Readiness for a new tissue, live | Hardly matters: at the next pause `VACT_LOOK_NEW` decides |
| `VACT_AGAIN` | `7.3` | Right after a border, the same tissue again needs this much more proof | 20 = it practically never happens |
| `VACT_LOOK_NEW` | `1` | Second look: readiness for a new tissue | Two tissues share a number: 6. One tissue gets two numbers: 0.5 |
| `VACT_ORDER` | `1` | Second look: what it costs when the layers come in a new order | – |

**5g – method 3: ROCKET picture filters** (`picture_features.py`, `border_finders.py`,
`layer_method.py`)

The 26 band levels of the last moments, side by side, are a small picture. 48 small random
filters slide over it. How often, and how strongly, does each of them respond? A filter looks
at 90 ms, so its answer is ready 80 ms later. You do not notice it, because everything is shown
120 ms late anyway.

These 144 numbers are brought down to the 7 that change most between stretches of sound,
compared with how much they flicker anyway (slow feature analysis). The filters and these 7
directions are fixed numbers in `picture_tables.npz`. They were computed once from needle
recordings, **without** telling which tissue was where. The other methods do not need them.

A new layer begins when the 7 numbers of the last moments stay away from the average of the
layer so far (CUSUM: what is too far away gives votes, what is not takes them back), or when
there is a clear pop after silence. Then the layer gets the number of the tissue that fits
best, or a new one. This is checked in every frame. What is over is never changed again, so an
early mistake stays.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `PICTURE_MS` | `400` | So much of the picture is described | Longer = steadier, but a new layer is seen later |
| `PICTURE_LEVEL_MS` | `1500` | ROCKET compares every point with the average of its band over this long | – |
| `ROCKET_SCALE` | `0.7` | How much differences count | Two tissues share a number: 1. One tissue gets two numbers: 0.5 |
| `ROCKET_LIMIT` | `2` | So far away from the layer so far (squared, in units of its usual change), votes for a border are collected | With a needle, the pop has mostly decided before; then this and the next value change little |
| `ROCKET_VOTES` | `40` | Votes needed for a border | – |
| `ROCKET_SMOOTH_MS` | `400` | "The sound now" is an average over about this long | – |
| `ROCKET_MIN_LAYER_MS` | `300` | Shortest layer | Borders for no reason: 1000 |
| `ROCKET_POP` | `2.5` | A pop with more proof than this is a border by itself (the proof: `BREAK_…` in 5e) | Layers are missed: 1.5. Borders for no reason: 5. 99 = never |
| `ROCKET_NEW` | `1` | Readiness for a new tissue | Two tissues share a number: 3. One tissue gets two numbers: 0.1 |
| `ROCKET_AGAIN` | `20` | Right after a border, the same tissue again needs this much more proof (20 = practically never) | – |

**5h – method 4: Bayesian change points** (`border_finders.py`, `layer_method.py`)

In every frame it asks: *since how many frames has this layer been going on?* Every answer
(0, 1, 2 … frames) has its own average sound and its own probability. When a short answer
becomes the most likely one, a new layer has begun that many frames ago. The second step is the
same as in method 3.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `BAYES_CHANCE` | `0.001` | How likely a new layer is in any one frame | Layers are missed: 0.01 (not more: then it finds nothing at all). Borders for no reason: 0.0001 |
| `BAYES_EVIDENCE` | `0.06` | How much one frame counts | Layers are missed: 0.1. Borders for no reason: 0.03 |
| `BAYES_MEMORY_MS` | `2500` | Answers up to this long are kept apart, longer ones are one | – |
| `BAYES_MIN_LAYER_MS` | `500` | Shortest layer | Borders for no reason: 1000 |
| `BAYES_POP` | `1` | A pop with more proof than this is a border, too | Borders for no reason: 2.5. 99 = never |
| `BAYES_NEW` | `1` | Readiness for a new tissue | Two tissues share a number: 3. One tissue gets two numbers: 0.3 |
| `BAYES_AGAIN` | `20` | Right after a border, the same tissue again needs this much more proof (20 = practically never) | 3 = the same number on both sides of a border is possible |

The hints with a number were checked on 33 sessions. Added up, each of them moves the number of
borders or tissues in the direction it says, some of them only a little.

### 4.8 Denoising

For the picture and the sound; the clustering does not depend on it. The static of the
converter is already gone before ([4.1](#41-needle-sensor-usb-cable)). What is left is
the normal, even hiss of sensor and amplifier.

All three methods work in the same way: the sound is cut into short pieces that
overlap. While the needle is in the air, VA learns how loud the static is at every
frequency. Then, in every piece, whatever is not louder than this static is turned
down. They differ in *how* they judge:

| `DENOISE_METHOD` | How it judges | Good at | Weak at |
|---|---|---|---|
| `"wavelet"` (standard) | Splits the sound into wavelet bands and compares **blocks of time** with the static: a short block (10 ms) finds single crackles, a long one (40 ms) finds soft, steady friction. It knows how much static flickers by chance | Leaves the least static and keeps the most faint crackle | Needs the most computing time; picture and sound come 19 ms later |
| `"gate"` | **Spectral gating**: louder than the static by `GATE_OPEN_DB` = let it through, otherwise turn it down. Neighbouring frequencies open and close together | Pops stay crisp | Faint crackle can be cut off |
| `"wiener"` | **Wiener filter**: every frequency is turned down by as much static as it holds. No "open" and "closed" | Least computing time, soft transitions | Faint crackle sounds a little duller |
| `"off"` | – | Nothing is changed (only the converter's static and the hum are gone) | |

![One recording without denoising, with the version before, and now](docs/denoising.png)

The two lower parts of the picture as sound, one after the other, as VA plays them:
[`docs/denoising.wav`](docs/denoising.wav) (first the version before, then now).

**Measured.** Left: static from the air was mixed into clean needle sounds, so the
right answer is known. The number says how far the crackle stands above everything that
does not belong to it (static that is left, or crackle that is missing); in brackets:
only the faint crackle. None of these sounds was used to choose the settings. Right:
the first 16 recordings with the real board, compared with "no denoising".

| | Public recordings | Rubber, foam, peel … with the real board | Static in the air | Static in silent moments of a contact |
|---|---|---|---|---|
| No denoising | 7.6 dB (0.2) | 2.2 dB (−2.0) | 0 dB | 0 dB |
| Version before (gate, 20 dB) | 10.0 dB (4.0) | 7.3 dB (3.8) | −17 dB | −12 dB |
| `"off"`: only the static filter | 9.9 dB (3.4) | 5.5 dB (1.8) | −7 dB | −6 dB |
| `"gate"` | 11.3 dB (5.9) | 9.9 dB (7.3) | −47 dB | −22 dB |
| `"wiener"` | 11.2 dB (5.9) | 9.9 dB (7.2) | −40 dB | −26 dB |
| `"wavelet"` | **11.6 dB (6.5)** | **10.2 dB (7.8)** | −46 dB | −25 dB |

So the three methods are close together, and all of them are clearly better than the
version before. Most of the gain comes from the static filter in front of them, and from
never judging a single point of the picture on its own, but always with its neighbours.
The wavelet is the standard because it keeps the most faint crackle. The loudest moments
stay as loud as they were (0.3 dB less on average). In 4 of 78 mixtures the version
before was better, all of them with loud crackle, where static hardly matters.

**When is the static learned?** Only while the clustering says "quiet", and never within
0.15 s of a contact: the needle can often be heard a little earlier than the clustering
notices it, and such a soft beginning must not count as static.

**6 – for all methods**

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `DENOISE_METHOD` | `"wavelet"` | Method that is chosen when the app opens | `"wavelet"`, `"gate"`, `"wiener"` or `"off"`. In the window you can change it at any time |
| `DENOISE_LEARN_SEC` | `2` | How slowly the learned static follows changes (s) | Longer (5) = steadier, shorter (1) = follows a changing background |

**6a – wavelet** (`wavelet_denoise.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `WDENOISE_DB` | `40` | Static is turned down by this much (dB) | The silence between the crackles sounds unnatural: 25 |
| `WDENOISE_STRENGTH` | `4` | How clearly a block must be louder than static ever gets by chance | **Static comes through: 6. Faint crackle is missing: 2.5** |
| `WDENOISE_SHORT_MS` | `10` | Short block, for single crackles | Shorter (5) = pops stay sharper, a little more static around them |
| `WDENOISE_LONG_MS` | `40` | Long block, for soft and steady friction | Longer (80) = fainter friction is heard, but static stays longer after a pop |
| `WDENOISE_VPO` | `4` | Wavelet bands per octave … | – |
| `WDENOISE_MIN_HZ` | `80` | … but no band is narrower than this | – |
| `WDENOISE_WINDOW_MS` | `25.6` | Length of the pieces of sound | Picture and sound come three quarters of this later |

**6b – gate** (`spectral_gate.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `GATE_DB` | `40` | Whatever is not louder than static is turned down by this much (dB) | The sound seems chopped: 25 |
| `GATE_OPEN_DB` | `7.4` | Louder than static by this much = let it through (dB) | Faint crackle is missing: 5. Static comes through: 9 |
| `GATE_WINDOW_MS` | `12.8` | Length of the pieces of sound | Longer = finer in frequency, but pops get a "shadow" of static |
| `GATE_SMOOTH_HZ` | `800` | Frequencies this close open and close together | – |
| `GATE_SOME`, `GATE_MOST` | `0.27`, `0.74` | It begins to open if the first share of these neighbours is loud, and is fully open at the second | – |
| `GATE_RELEASE_MS` | `50` | How slowly it closes | Chirping static ("musical noise"): 100 |

**6c – Wiener** (`wiener_filter.py`)

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `WIENER_DB` | `40` | Static is turned down by at most this much (dB) | – |
| `WIENER_OVER` | `1.7` | The static counts as this many times louder than it is | Static comes through: 2.5. Faint crackle is missing: 1.2 |
| `WIENER_MEMORY` | `0.97` | How much the piece before counts | Chirping static: 0.98. Crackle sounds dull: 0.9 |
| `WIENER_WINDOW_MS` | `12.8` | Length of the pieces of sound | – |

**Why not only a denoiser?** It removes what is there *all the time*. It cannot remove
what comes *together with the contact*: hum carried by the hand, the slow push, the
crackling staircase of the converter, a vibrating table. So the signal is cleaned in
this order: static of the converter ([4.1](#41-needle-sensor-usb-cable)), slow force,
hum ([4.2](#42-hum-filter)), and then the denoiser.
Measured on the first real recordings (all hum lines together, in steps of the
converter; 0.31 steps are there even without hum):

| | In the air | Touching, silent material |
|---|---|---|
| No filter | 1.52 | 1.76 |
| Spectral gate alone | 0.07 | 1.08 |
| Hum filter alone | 0.18 | 0.38 |

The clustering has its own gate (`TISSUE_GATE_DB` in 5f). It works on the 26 bands and
is used only to decide *which* tissue it is. Whether there is contact at all is
decided without a gate: a gate makes quiet unnaturally even, and then every breath
looks like contact.

### 4.9 Replay

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `REPLAY_PACKET_MS` | `10` | A recording is fed in in pieces of this length | – |
| `REPLAY_LOUD` | `0.03` | The sound of a recording that is louder than this (needle board: 0.02 to 0.04, 1 = the most possible) is turned down to it, so that the gain slider means about the same for every recording. Only the sound, not the picture | Recordings from elsewhere are too loud: 0.01 |

Presses of the BOOT button are replayed, too, if `marks.csv` lies next to a recording that
VA has saved. The same is true for your labels (`labels.csv`).

### 4.10 Labels

How to label: [section 2](#your-labels-the-desired-result). These settings never change what
the methods do.

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `LABEL_LATE_MS` | `150` | People press and release the keys this much too late; the labels are moved back by it | Your labels begin before the signal does: 0. They begin after it: 250 |
| `LABEL_LEAST_MS` | `100` | A key that was down for a shorter time was touched by accident | – |
| `LABEL_GAP_MS` | `500` | A break between two labels up to this long is the moment in which you changed the key. After a longer one, the needle was in the air in between | – |
| `LABEL_EDGE_MS` | `100` | Moments this close to the beginning or the end of a label do not count | You press roughly: 200 |
| `LABEL_NEAR_MS` | `300` | A border counts as found if the method saw one this close to yours | – |

For `improve.py`:

| Parameter | Standard | What it is | How to change it |
|---|---|---|---|
| `IMPROVE_TRIES` | `80` | So many combinations of settings are tried | Many labeled recordings (30 and more): 200. It takes longer |
| `IMPROVE_AT_ONCE` | `4` | So many recordings are computed at the same time | The computer is too slow for other work meanwhile: 2 |
| `IMPROVE_ENOUGH` | `10` | With fewer labeled recordings, no result is trusted | Do not lower it |
| `IMPROVE_LEAST` | `0.01` | A smaller gain is not worth a change (0.01 = 1 % of the labeled time) | – |
| `IMPROVE_LUCK` | `0.05` | Nothing is recommended that pure luck would give more often than this (0.05 = in 5 % of the cases) | Stricter: 0.01 |
| `IMPROVE_SETTINGS` | a table | What may be changed for each method, and from where to where | Add a setting with its lowest and highest value |

---

## 5 What to change when…

The advice about tissues and layers is for method 2. For the others, first try whether another
method in the list sees it better; their own settings are in [4.7](#47-the-other-methods).

| You see | Try this, in this order |
|---|---|
| Contact is not noticed, or soft tissue is shown as "Quiet" | 1. Hold the needle really still in the air at the start: VA learns there what "no contact" is. 2. `TOUCH_TIMES = 4`. 3. Turn up the **amplifier gain**. In a WAV file: `CONTACT_SENSITIVITY = 1`, and for silicone or gelatine `CONTACT_HOLD_VOTES = 10` |
| A faint tissue is missed next to a loud one | `CONTACT_SHARE = 0.25` |
| Moving the needle in the air is shown as a tissue | `TOUCH_TIMES = 7`. In a WAV file: `CONTACT_SENSITIVITY = -1` |
| The insertion ends too late or too early on screen | `TOUCH_WINDOW_MS = 180` (sooner) or `350` (later) |
| Silence is shown as a tissue | Hold the needle still and press **Re-learn quiet** |
| One tissue gets two numbers | 1. Every insertion goes into one material? Switch off **"Find layers inside one insertion"**. 2. `TISSUE_SENSITIVITY = -1` |
| A layer is missed, or begins at the wrong place | 1. Push steadily, without pauses: a new layer is only looked for while the needle is pushed. 2. Tell the border yourself: **BOOT button = new layer**. 3. `BREAK_JUMP_DB = 4`, or `TISSUE_NEW_LAYER_PROOF = 2.5` |
| Two tissues share one number | `TISSUE_SENSITIVITY = 1`. If other layers now fall apart, put it back. If they are neighbours: **BOOT button = new layer** |
| Insertions are cut in two | Switch off "Find layers inside one insertion", or `TISSUE_NEW_LAYER_PROOF = 5` |
| Every loud crackle starts a new tissue | `BREAK_JUMP_DB = 7` |
| One layer flickers 1-2-1-2 | `TISSUE_FLICKER_PIECES = 3` |
| The label changes while the needle moves | Normal in the first moments. Otherwise `TISSUE_HOLD = 2` |
| "signal too strong (clipping)", or flat tops in the plot | Turn down the amplifier gain. In such moments nothing can be heard. If only the slow push of the hand is too strong, a high-pass (about 20 Hz) between sensor and amplifier is the best cure |
| Static in the picture or in the sound | `WDENOISE_STRENGTH = 6`. If it is there only while the needle touches, look for its source: a vibrating table, a power supply, a cable that moves |
| Faint crackle is missing | `WDENOISE_STRENGTH = 2.5`. Or choose another method in the list, or "Denoise: OFF" |
| The silence between the crackles sounds unnatural | `WDENOISE_DB = 25` |
| "steps of another board (learn_steps.py)" | Another ESP32-S3 is connected. Measure its steps once ([section 4.1](#41-needle-sensor-usb-cable)) |
| "… is used by another program" | Close the Arduino Serial Monitor |
| "No data from the board" | Is `needle_usb_v6` on it? Is "USB CDC On Boot" enabled? Use a USB *data* cable |
| A steady tone in the background | VA removes it after about 3 s of contact. For the next time, write its frequency into `TONES_HZ` (mouse over the wavelet) |
| A tissue that whistles disappears | `TONE_FIND = False` |
| The live sound is too quiet or too loud | The **Gain** slider. With "Auto": `AUDIO_LOUD_DB = -10` or `-20` |
| Lost data ("… ms lost") | Plug the board directly into the computer, without a hub |
| The sound crackles | `AUDIO_BLOCK = 1024` |
| VA should fit your own materials better | [Label](#your-labels-the-desired-result) 10 to 20 recordings, then `python improve.py` |
| Your labels begin before the signal, or after it | `LABEL_LATE_MS = 0`, or `250` |
| The computer is too slow | "Denoise: Wiener" (needs the least computing), wavelet picture off, or `SCREEN_HZ = 20` |

---

## 6 How good is it?

**In short**

- **VACT is the standard now.** On 120 new exam sessions it has the right layer 72 % of the
  time live and 78 % after the last pause. VA has 66 and 64 %. On the five marked recordings
  both are equally good (94 and 95 %). See
  [the comparison of 100 online methods](#the-comparison-of-100-online-methods).
- **With the real board VA can listen *and* feel.** On five recordings in which the true
  layers were marked by hand it shows the right layer 95 % of the time, and 91 % already
  live. The second version had 35 % in a blind test. The 95 % is **not** a blind test:
  VA was improved with exactly these recordings. New ones will come out lower.
- **39 live methods were compared**, by eye first and then by numbers
  ([the big comparison](#the-big-comparison-39-live-methods)). VA's own combination came out
  first both times, by eye clearly, by numbers only just. **VA and the two most different ones
  of the five best are in the app** ([how they do there](#the-first-three-methods-in-the-app)).
- **If you tell the borders with the BOOT button**, the right number of tissues is found
  in 79 % of the sessions instead of 45 % (simulated presses).
- **Every insertion goes into one material:** switch off "Find layers inside one
  insertion". Two clearly different materials are then told apart almost always (99 %
  of the insertions, the right number of tissues in every session). Zucchini and
  chicken from the same table: 92 %, and the right number in 5 of 7 sessions.
- **Difficult:** neighbours that sound alike (foam and sponge, cardboard and foam), three
  or more tissues, very soft tissue, and recordings without the force of the hand.

### Recordings with marked layers

![Five recordings: marked by hand, the second version, and now](docs/marked_recordings.png)

Five recordings of rubber, foam, sponge and cardboard, made with the second version of
VA ("before" in the picture). Afterwards the person who pushed the needle marked on the
pictures when it entered which layer. So for the first time the true answer is known.

| | Right layer, in the end | Right layer, live | Contact noticed | Beginnings of layers found |
|---|---|---|---|---|
| Second version (blind test) | 35 % | 37 % | 59 % | 6 of 13 |
| The same with the new static filter (blind test) | 52 % | 52 % | 88 % | 9 of 13 |
| **Now** (improved with these recordings) | **95 %** | **91 %** | **98 %** | **10 of 13** |
| Now, average with four slightly changed copies of each ¹ | 93.5 % | 91 % | 98 % | 10 of 13 |

*Right layer:* share of the marked contact time. Each of VA's numbers is matched with one
marked layer; two layers that share a number cannot both be right. The 0.1 s around a
border do not count. *Beginning found:* at most 0.4 s away from the mark.

¹ Moved by a few milliseconds, with extra static, or with the beginning cut off. This
shows that the result does not hang on a detail; it does not replace new recordings.

**What the marks showed, and what is different now**

| What was wrong | What is different now |
|---|---|
| Rubber and foam can be almost silent, and 41 % of the contact was not noticed | VA feels the force of the hand in the slow part of the signal (5b in [4.6](#46-tissue-clustering)) |
| The static of the converter covered faint sounds | Static filter ([4.1](#41-needle-sensor-usb-cable)) |
| The needle breaks into the next layer with a short pop, and then it is often silent again | The pop itself counts as proof of a new layer (5e) |
| Silent moments inside a layer looked like another tissue | They hardly count any more; loud moments count most (5d) |
| "New layers" appeared while the needle was pulled out | A new layer can only begin while the needle is pushed (5e) |

Every part is needed. The same five recordings with one part switched off:

| Switched off | Right layer | Live | Contact noticed | Beginnings found |
|---|---|---|---|---|
| Nothing | 95 % | 91 % | 98 % | 10 of 13 |
| The force (VA only listens) | 54 % | 52 % | 87 % | 9 of 13 |
| The pops | 55 % | 57 % | 98 % | 4 of 13 |
| "Silent moments count less" | 82 % | 75 % | 98 % | 10 of 13 |
| The gate of the clustering | 90 % | 86 % | 98 % | 10 of 13 |

**No setting sits on a knife's edge.** The 20 most important settings of 5b to 5f were made
smaller and larger, one at a time. The result (average of the copies) stayed between 84 %
and 94 %. (Measured with the third version. The threshold for contact is new since then: it
sets itself, and gave the same result with a force signal 4 times weaker and 4 times
stronger.)

**Still wrong**

- *Rubber, foam, sponge*: foam and sponge share a number. *Rubber, cardboard, foam,
  sponge*: the thin cardboard and the foam share one.
- *Rubber & sponge*: the contact is noticed 0.8 s after the mark. Until then the signal
  shows neither force nor sound. Live, a loud burst and what follows get a color of their
  own for 1.7 s; when the insertion ends it is repainted.

### The first recordings with the real board

![The first 11 recordings](docs/first_recordings.png)

Eleven earlier recordings with two to six layers of orange peel, rubber, cardboard,
paper, foam and sponge. Here **nobody marked the layers**, so the picture shows what VA
finds, not whether it is right.

For the first seven, the layers had once been read from the wavelet by eye, and the
second version was tuned with that. It agrees with 90 % of this reading, the version with
force and pops with only 77 %. But the force now shows that the reading itself was partly
wrong: in at least four of the seven, the "silent last layer" was mostly the needle
being pulled out. This is why marks matter more than any other test: **after a
recording, write down when the needle entered which layer** (the BOOT button of the
board does it while you push, see [7](#7-saved-files)).

### The BOOT button

54 sessions were glued together from real layers of the 16 recordings, in new orders, so
the true borders are known. A simulated person pressed BOOT at every border inside an
insertion, but not exactly at the right moment:

| | Right layer, in the end | Live | Right number of tissues |
|---|---|---|---|
| No presses: VA finds the layers alone | 80 % | 80 % | 45 % of the sessions |
| Presses 0.2 s late, give or take 0.15 s | **92 %** | **92 %** | **79 %** |
| Presses 0.35 s late, give or take 0.25 s | 88 % | 88 % | 72 % |
| 0.2 s late, and 3 of 10 presses forgotten | 89 % | 89 % | 75 % |

### 200 online methods, and a blind test

![The 200 best](docs/ranking_200.png)

231 online methods were tested on the 5 marked recordings (and 40 sessions glued from them), and on 8
new recordings (apple, then squishy). The new ones were opened only after all methods, settings and
rules had been fixed and published. Share of the time with the right tissue, live, every layer
counts the same:

| | Score | Old | New (blind) |
|---|---|---|---|
| **VACT 2**, taught, tests itself | **79.6 %** | 78.6 % | **80.6 %** |
| VACT without marks | 76.1 % | 78.6 % | 73.6 % |
| Best other method (wavelet packets + pops) | 72.7 % | 76.6 % | 68.8 % |
| VA | 70.1 % | 71.8 % | 68.4 % |
| Always the same number | 43.6 % | 37.9 % | 49.2 % |

- If the recordings are drawn again at random, VACT is first in 96 % of the draws. The other places are
  much less certain: about 6 points can be luck.
- On the new recordings alone, k nearest neighbours is as good as VACT 2 (80.1 %), and without
  marks LBP was better than VACT (78.5 %).
- Places on the old recordings say almost nothing about places on the new ones (rank correlation 0.05).
- All 8 new recordings have two layers in the same order. Cutting each one in the middle, which needs
  to know the end, gives 77.5 %.

All 200 are in [docs/ranking_200.csv](docs/ranking_200.csv).

### The comparison of 100 online methods

> **This older comparison has faults**, found later. All methods got the pop detector of VA as a
> helper, and for many of them it did the work: 7 methods had the same score in all 120 sessions of the
> last test. These sessions were glued from the same five recordings that the methods had been tuned
> with. And simple answers were not shown: "always tissue 1" already gets 51–56 % with that
> score. The comparison above does it better.


![VACT, 100 online methods and 11 others on the five marked recordings](docs/comparison_100.png)

The 39 methods of the [first comparison](#the-big-comparison-39-live-methods), 50 others and 22
more, on the same recordings. All numbers are in `docs/comparison_100.csv`.

**What counts as online?** A method that gets one moment after the other, keeps a memory of
limited size, and never uses what comes later. 100 of the methods are like that. 11 others look
at a whole picture at once, and could only be made live with a window of the last seconds: they
are in a block of their own. For every method it was tested that it does not look ahead: a
recording is cut off in the middle, and what was shown up to there must be exactly the same.

**The rules.** Everybody gets the same sound and the same contact, and shows its answer 120 ms
after the needle. Every method had 32 tries to find its settings. The settings used for a
recording were chosen without this recording. Then came an exam: 120 sessions that were made
after everything was decided.

| | Five marked recordings, live | 40 new sessions, live | Exam: 120 new sessions, live | Exam, after the last pause |
|---|---|---|---|---|
| **VACT**, as it is in the app | 94 % | – ¹ | **72.2 %** | **78.1 %** |
| VACT with 32 tries, like the others | 94 % | 74 % | 72.2 % | 77.0 % |
| Haralick (first of the 100) | 94 % | 74 % | 70.5 % | 74.3 % |
| ROCKET (method 3) ² | 83 % | 69 % | 69.9 % | 72.7 % |
| Only the pops, no other sign of a border | 86 % | 70 % | 70.7 % | 72.5 % |
| VA (method 2), as delivered | 91 % ³ | 68 % | 65.6 % | 63.8 % |
| k-means, moment by moment | 63 % | 59 % | 60.5 % | 61.5 % |

¹ Its settings were chosen with them. ² With the settings of the app it has 92 % on the five
recordings; they are the ones it was made with. ³ Its settings were improved with exactly these
five.

**What can be learned from it**

- **Live, about the first 30 are nearly equal.** VACT is first, but only 1 to 2 points ahead of
  them, and the uncertainty is 2 to 5 points. Do not read anything into the order of the first
  places. Ahead of VA, VACT is by 6.7 points (likely range: 1 to 12).
- **After the pause VACT is ahead more clearly:** 14 points before VA (8 to 21), 5 before ROCKET
  (1 to 10), 4 before Haralick (0 to 8). The closest one is Tamura texture, 3 points behind; there
  the likely range (−1 to 7) does not rule out a tie. The lead comes from the second look on top of
  a good description of the sound.
- **The second look can be wrong for a moment.** In the demo it splits zucchini into two numbers at
  9 s and puts them together again at the next pause, 1.5 s later. In the end 8 of 8 insertions are
  right. The live value does not contain such a repainting, only what was shown at the needle.
- **Where VACT is weaker than VA:** in a very even sound without any crackling. In 24 artificial
  sessions of plain noise, with one tissue and a short stop of the needle, VACT gave this one
  tissue two numbers in 10 of them, VA in none. In the 11 recordings with a known order VACT is
  level with VA live (77 and 78 %) and a little behind after the end (73 and 77 %). If one tissue
  gets two numbers on your board, choose method 2.
- **The needle itself finds the borders.** "Only the pops" is as good as most change detectors,
  and many of them chose settings with which they hardly ever fire. Texture, on top of the pops,
  finds some more borders. Without the pops, Spectral flux (74 %) and Page-Hinkley (73 %) are
  the best; VACT has 72 %.
- **Texture beats color.** Haralick, LBP, HOG and Gabor are the first five together with VACT.
  All of them look at the pattern in the wavelet picture, not at which band is loud.
- **Moment by moment does not work.** The 30 clustering methods that put every 10 ms into a group
  (k-means, DenStream, SOM, BIRCH ...) have 60 % in the middle, not much more than "no borders at
  all" (58 %).

**How fair is it?** There are only five recordings with marked layers. The new sessions are glued
from their layers: new situations, but not new measurements. The way VACT works was chosen with
the same five recordings, and it was tuned longer than the others. There were two exams: after the
first one (VACT 72 % live, 79 % at the end) two faults were repaired that the tests of the app had
shown. So the exam was repeated with 120 other sessions. The table shows the second one. Claude, the AI that wrote VACT,
also made the comparison. The next real test is a new recording with your labels:
`python improve.py --check` compares all four methods of the app on it.

### The big comparison: 39 live methods

![Five marked recordings, thirteen methods](docs/comparison.png)

As many methods as could be found that work live and need no training: change points,
hidden Markov models, stream clustering, image methods on the wavelet picture, and
methods from other fields (brain electrodes, soil probing, music, video). One of the 39,
"no borders at all", is only there for comparison. All got the same input and the same
contact. The settings of the others were searched automatically on a practice part: pieces
of the own recordings in new orders, and public recordings. VA kept its settings.

Then they were judged twice. **First by eye:** their colored strips were drawn below the
wavelet picture, with random letters instead of names, and got grades from 0 to 10. Only
then were the names uncovered. The best went into a final with 12 new sessions. **Then by
numbers**, on 221 other sessions (the exam): the share of the contact time with the right
color, half live and half in the end, averaged over six kinds of recordings.

| Method | By eye, first round | By eye, final: all (own board / public) | Exam |
|---|---|---|---|
| **VA** | **7.6** | **8.5** (9.3 / 7.8) | **72.4** |
| VA with picture features built in | – | 8.0 (9.3 / 6.8) | – ¹ |
| Four methods that vote | – | 7.9 (9.2 / 6.6) | 70.3 to 72.7 ² |
| ROCKET (random filters on the picture) | 7.4 | 6.1 (8.5 / 3.8) | 70.8 |
| Bayesian change points | 7.3 | 6.1 (6.5 / 5.8) | 68.1 |
| CUSUM with picture features | – | 6.1 (6.2 / 6.0) | 71.1 |
| Likelihood ratio, one step | 7.1 | 6.0 (6.2 / 5.8) | 68.5 |
| Local binary patterns (picture) | 6.2 | 6.0 (8.3 / 3.6) | 69.4 |
| Mumford-Shah (picture made of smooth pieces) | 7.5 | 5.6 (5.8 / 5.3) | 66.6 |
| CUSUM | 5.9 | 5.2 (7.6 / 2.8) | 68.8 |
| Wavelet maxima (soil probing) | 6.7 | 4.9 (5.9 / 3.8) | 67.5 |
| Self-similarity (Foote, music) | 6.1 | 4.6 (5.8 / 3.4) | 67.1 |

¹ Only tried on the practice part. There the strong versions were up to 2 points better,
but on the five marked recordings they fell from 95 % to between 76 % and 87 %.
² 751 different votes were tried. VA alone had 73.0 in the same calculation.

The other 29, by eye / exam: video background 5.7 / 68.0 · joining neighbours (soil) 5.7 /
64.9 · Felzenszwalb 5.7 / 63.2 · ClaSS 5.6 / 64.9 · hidden Markov model with many
explanations 5.5 / 60.5 · HOG 5.2 / 70.2 · blocks of the picture 5.1 / 67.7 · only pops 5.1 /
67.7 · brain electrode 5.0 / 67.5 · the Markov model with pops 4.8 / 62.9 · cepstrum 4.7 /
68.9 · ART 4.6 / 61.4 · Haralick texture 4.5 / 69.5 · Dirichlet mixture 4.4 / 66.6 · needle
events 4.3 / 67.6 · band levels only 4.2 / 66.9 · pcStream 4.2 / 62.9 · EDMStream 4.0 /
64.4 · hidden Markov model 3.9 / 59.1 · Gabor 3.8 / 65.5 · Markov model with pops 3.8 / 60.8 ·
BIRCH 3.8 / 66.5 · Chinese Whispers 3.7 / 65.4 · DBSTREAM 3.7 / 61.5 · online k-means 3.6 /
61.3 · DenStream 3.5 / 64.5 · NEWMA 3.0 / 65.8 · Gaussian mixture 2.7 / 62.1 · GWR 2.6 / 65.3 ·
no borders at all 2.3 / 63.4.

**What can be learned from it**

- VA *is* a combination: the force and CUSUM for the contact, a likelihood ratio and the
  pops for the borders, a Bayesian mixture for the numbers. Letting it vote with other
  complete methods did not make it better.
- Methods that first look for borders and then compare whole pieces are at the top.
  Methods that judge every moment alone (k-means, Markov models, stream clustering) are at
  the bottom.
- Picture features (ROCKET, HOG, texture) make simple methods better (CUSUM: from 68.8 to
  71.1). Built into VA, they make it share numbers between tissues more often: it then
  found the right number in 3 to 10 of the 16 own recordings, instead of 13.
- On the five marked recordings VA would fall behind ROCKET (93 %) without the force
  (54 %), without the pops (55 %) or without "silent moments count less" (82 %).

**How fair is it?** The grades were given by Claude, the AI that also wrote VA. The names
were hidden, but it had seen the marks and VA's results on the own recordings before. And
some of the public recordings had been used while VA was developed. So look at the
picture above with your own eyes, and take the small lead in the exam with a grain of
salt: 1.6 points ahead of the best single method, and only 0.3 ahead of the best vote. All methods had the most trouble in the same places: recordings of a robot
whose motor is louder than the needle, and very faint tissue without the force.

### The first three methods in the app

For one version, the five best of the final were in the app. Two of them were removed again,
because they were redundant. These are the four methods next to VA, on 154 sessions with known
tissues:

| Method | Same colors as VA | If you always took the better one of VA and this method |
|---|---|---|
| VA + picture features (removed) | 90 % | 2.2 points more than VA alone |
| Vote of 4 methods (removed) | 89 % | 2.6 points more. It never saw a real border that VA had missed |
| **ROCKET picture filters** | 79 % | **3.5 points more** |
| **Bayesian change points** | 77 % | **3.0 points more** |

So ROCKET and the Bayesian method are not better than VA, but they are the ones that really
have an opinion of their own. This is how the three do in the app: share of the contact time
with the right color, **in the end / live**.

| Method | Five marked recordings ¹ | Own layers, glued in new orders (48 sessions) | Public: two or three layers per insertion (65) ² | Public: one material per insertion (33) ² |
|---|---|---|---|---|
| **VA** | **95 / 91 %** | 81 / 81 % | 52 / 48 % | 75 / 76 % |
| **ROCKET picture filters** | 91 / 92 % | 81 / 81 % | 49 / 47 % | 75 / 73 % |
| **Bayesian change points** ³ | 85 / 81 % | 83 / 80 % | 47 / 45 % | 71 / 71 % |

¹ Read from the real window, while the recordings were replayed.
² By sound alone, without the force. The hard ones are in there, too: a robot with a loud
motor, and neighbours that sound alike.
³ Better than in the comparison. There it forgot after 2.5 seconds when a layer had begun, and
then often cut it in two. That is repaired: on the marked recordings it is right 85 % of the
time instead of 76 %.

By eye, VA was clearly ahead, and it stayed the standard until VACT. This table is a check of the app, not a
new competition: about half of these sessions had also been used to choose settings.

**Use them as three opinions.** If you are not sure about a border, freeze the picture and press
2, 3 and 4. A border that at least two of the three see is much more often real:

| So many of the three see the border | Own layers | All 146 sessions |
|---|---|---|
| All 3 | 42 of 42 | 46 of 50 (92 %) |
| 2 | 2 of 2 | 54 of 69 (78 %) |
| Only 1 | 3 of 9 | 91 of 213 (43 %) |

**Still missing.** On the five marked recordings, VA misses two of the borders you can hear: foam
to sponge, and cardboard to foam. Both come after a layer that lasted only half a second. The
other methods miss them as well.

**What helps now is labels, not more methods.** Your own marks on these five recordings are saved
as labels next to them. `improve.py` shows why five are not enough: the best of 40 other settings
was right 95 % of the time (live, too) on the recordings it was chosen for, but only 87 % (live:
83 %) on the ones that had no part in the choice. So nothing was changed.

### The test with public recordings

299 test sessions (113 minutes) were joined from
[public recordings](#public-recordings-used-for-the-tests) of real insertions:
zucchini, chicken, pork and gelatine by hand, wet foam by a robot arm. They went
through a model of the needle board (its converter, noise, some hum, loudest
moments at 400 mV) and then through the app's own code. In addition, 134 **layered
insertions** were put together from them: 2 to 4 layers of 0.8 to 3 seconds, one
directly after the other.

**These recordings contain only sound.** The force of the hand was never recorded, so VA
can only listen here. The tables show what the clustering does without its sense of
touch, for example with a WAV file. They were measured with the third version. Only one
thing has changed in the clustering by sound since then: in crackling layers it now takes a
bigger change to be a border. That gives a quarter fewer false borders, and the share of right
colors stays the same within one point (test 9 [below](#how-the-present-version-came-about)).

No setting was chosen because it was good for these sessions. But they are the same ones
as for the version before, and they were looked at several times during the work. So they
are no longer completely new to VA.

| Column | Meaning |
|---|---|
| **Insertions** | Insertions (or layers) that have the right color in the end, after the last pause |
| **Live** | Contact time that had the right color the moment it appeared on screen |
| **Quiet** | Time without contact (waiting, moving through the air) shown as quiet |
| **Number** | Sessions in which exactly the right number of tissues was found |

### Results

| Situation | Sessions | Insertions | Live | Quiet | Number | "Find layers" off: insertions / number |
|---|---|---|---|---|---|---|
| Two clearly different materials ¹ | 77 | 97 % | 89 % | 97 % | 84 % | 99 % / 100 % |
| Two materials of any kind, each push up to 6 dB louder or softer | 45 | 89 % | 81 % | 96 % | 76 % | 91 % / 91 % |
| Zucchini and chicken, same day and setup | 7 | 96 % | 83 % | 86 % | 14 % | 92 % / 71 % |
| Two kinds of pork (loin, liver, fat) | 21 | 63 % | 57 % | 97 % | 52 % | 62 % / 48 % |
| One material, 6 insertions | 24 | 96 % | 83 % | 92 % | 75 % | 97 % / 83 % |
| One material, 12 insertions | 18 | 91 % | 81 % | 95 % | 72 % | 96 % / 83 % |
| One material, each push up to 6 dB louder or softer | 24 | 84 % | 75 % | 93 % | 50 % | 88 % / 62 % |
| Three materials | 20 | 82 % | 68 % | 98 % | 45 % | 82 % / 45 % |
| Two layers inside one insertion | 8 | 75 % | 65 % | 89 % | 0 % | 53 % / 25 % |
| Another sensor type: one material | 10 | 97 % | 92 % | 89 % | 10 % | 97 % / 80 % |
| Another sensor type: zucchini and chicken | 11 | 68 % | 58 % | 88 % | 45 % | 55 % / 36 % |
| Materials inside gelatine | 34 | 33 % | 31 % | 93 % | 24 % | 36 % / 15 % |
| **All** | **299** | **82 %** | **73 %** | **95 %** | **59 %** | 83 % / 71 % |
| **Layered insertions, 2 to 4 layers** | **134** | **76 %** | **68 %** | **98 %** | **59 %** | 56 % / 17 % |

¹ All of these pairs were recorded on different days, some in different labs. That
makes them easier to tell apart, so this line is a little too good. **Zucchini and
chicken is the fairest line for "two fruits on one table".**

**What finding layers costs.** While VA looks for layers, it sometimes cuts off the
beginning or the end of an insertion as a small extra tissue (too many tissues in 25 %
of the sessions, instead of 7 %). The check box "Find layers inside one insertion" lets
you choose:

| | 299 sessions: insertions / number | 134 layered insertions: layers / number |
|---|---|---|
| Find layers: on (standard) | 82 % / 59 % | **76 %** / **59 %** |
| Find layers: off | 83 % / **71 %** | 56 % / 17 % |
| Second version, find layers: on | 83 % / 64 % | 77 % / 59 % |

So if every insertion goes into one material only, switch it off (last column of the
big table).

**What the gate of the clustering brings** (`TISSUE_GATE_DB`):

| | 299 sessions: insertions / number | 134 layered insertions: layers / number |
|---|---|---|
| With the gate (standard) | 82 % / 59 % | **76 %** / **59 %** |
| Without | 82 % / 67 % | 71 % / 48 % |

### An earlier, smaller comparison

Made with the third version and the 299 public sessions above. Same sessions, same score,
same cleaned signal. The published methods are own
implementations after the papers in section 9; they use the same 26 numbers. They were
tuned on the same older recordings as VA, but not again for the new input and for
layers, which makes the last column a little unfair to them. A delay of up to 0.4 s was
not counted against any other method. Bold: the best of all that must find out the
number of tissues by themselves.

| Method | Two clearly different: insertions / number | All: insertions | Live | Quiet | Number | Layered: layers / number |
|---|---|---|---|---|---|---|
| **VA** | **97 % / 84 %** | **82 %** | **73 %** | **95 %** | **59 %** | **76 % / 59 %** |
| Earlier classifier (`record_analyze_v1.py`) | 80 % / 5 % | 74 % | 67 % | 29 % | 15 % | not tested ³ |
| Hidden Markov model | 89 % / 39 % | 77 % | 69 % | 89 % | 39 % | 58 % / 37 % |
| Online k-means | 88 % / 25 % | 75 % | 67 % | 90 % | 28 % | 62 % / 41 % |
| Change points + clustering | 91 % / 32 % | 75 % | 66 % | 91 % | 37 % | 62 % / 45 % |
| Hidden Markov model, *told* the right number | 75 % / – | 75 % | 71 % | 73 % | – | 77 % / – |
| Online k-means, *told* the right number | 70 % / – | 69 % | 61 % | 84 % | – | 65 % / – |

³ The layered insertions were put together from the 26 band levels; this method needs
the sound itself.

VA is the best in total, but **not everywhere**. In these situations some other method
had more insertions right (not always the same one):

| Situation | VA | Best other method |
|---|---|---|
| Materials inside gelatine | 33 % | 58 % – Markov model, told the number |
| One material, push varies | 84 % | 96 % – Markov model |
| Two kinds of pork | 63 % | 74 % – k-means, told the number |
| Two layers inside one insertion | 75 % | 84 % – Markov model |
| Another sensor type: one material | 97 % | 100 % – Markov model, told the number |
| One material, 6 insertions | 96 % | 99 % – Markov model |
| One material, 12 insertions | 91 % | 92 % – Markov model, told the number |

The earlier classifier shows some tissue almost all the time (quiet is right in only
29 %); that is why it finds some very soft contacts that VA misses.

### Speed

- Everything on screen is about 150 ms old (120 ms with "Denoise" off, 135 ms with the
  gate or the Wiener filter).
- **Contact and new layers are there in time.** In the 16 real recordings, 17 of 20
  contacts and 24 of 26 new layers had their color from the first moment on the
  screen. The others came 0.1 to 0.4 s late.
- By sound alone (public recordings) it takes a little longer. A tissue that was met
  before has its right number within 30 ms in 9 of 10 cases. A new, clearly different one
  has its own color at its first insertion in 95 %. A new *layer* is 20 ms late in the
  middle, and more than 130 ms in one of four.
- All four methods together need about 0.6 ms for 10 ms of sound (measured on the computer of
  the new comparison; VACT alone 0.2 ms). Inside the running app it is
  a little more, because they share the processor with the picture and the sound. Before VACT,
  the whole app used about 87 % of one processor core of a 2019 laptop (Intel i5-8279U); VACT
  adds about 2 percent (0.2 ms of every 10 ms). The other cores are free. The picture moves 31 times per second.

### What the two general settings do

Insertions / right number, public recordings, without the force. Both settings run from −3
to +3. Measured afterwards on every second session; the standard was not chosen from these
tables.

| `TISSUE_SENSITIVITY` | One material | Two clearly different or zucchini + chicken | Two kinds of pork | Three materials | Layered insertions |
|---|---|---|---|---|---|
| −2 | 98 % / 90 % | 99 % / 100 % | 50 % / 9 % | 67 % / 0 % | 62 % / 31 % |
| −1 | 96 % / 81 % | 99 % / 95 % | 57 % / 27 % | 80 % / 40 % | 69 % / 42 % |
| **0** | 93 % / 76 % | 98 % / 79 % | 63 % / 64 % | 80 % / 40 % | 75 % / 60 % |
| +1 | 87 % / 62 % | 96 % / 67 % | 66 % / 82 % | 81 % / 40 % | 73 % / 58 % |
| +2 | 79 % / 29 % | 95 % / 62 % | 64 % / 45 % | 81 % / 30 % | 73 % / 58 % |

| `CONTACT_SENSITIVITY` | Quiet shown as quiet | One material | Two clearly different or zucchini + chicken | Gelatine and one or two materials | Layered insertions |
|---|---|---|---|---|---|
| −2 | 99 % | 76 % / 76 % | 69 % / 71 % | 14 % / 15 % | 57 % / 47 % |
| −1 | 98 % | 91 % / 81 % | 91 % / 81 % | 24 % / 31 % | 69 % / 53 % |
| **0** | 95 % | 93 % / 76 % | 98 % / 79 % | 37 % / 31 % | 75 % / 60 % |
| +1 | 90 % | 89 % / 48 % | 98 % / 76 % | 48 % / 31 % | 79 % / 62 % |
| +2 | 83 % | 88 % / 38 % | 98 % / 48 % | 52 % / 31 % | 81 % / 60 % |

**So, with the needle board:** leave both at 0. On the five marked recordings
`TISSUE_SENSITIVITY = -1` is just as good, `+1` is worse (83 % right). `CONTACT_SENSITIVITY`
does nothing there, because the force decides.

**With sound alone:** one material per insertion → leave them at 0 and switch off "Find
layers inside one insertion"; that keeps similar tissues apart better than
`TISSUE_SENSITIVITY = -1`. Very soft tissue → `CONTACT_SENSITIVITY = 1`.

### Hard conditions

Two different materials, 24 sessions per line (so one session is 4 % in the last
column). Again public recordings, so without the force.

| Condition | Insertions | Quiet | Number |
|---|---|---|---|
| Normal (400 mV, some hum) | 98 % | 96 % | 83 % |
| Strong signal without hum (800 mV) | 97 % | 95 % | 83 % |
| Weak signal: 200 mV | 97 % | 96 % | 88 % |
| 100 mV | 92 % | 97 % | 88 % |
| 50 mV | 85 % | 97 % | 83 % |
| Strong hum (60 mV, three times that while touching) | 98 % | 95 % | 88 % |
| Noisy amplifier (3 mV) | 93 % | 97 % | 79 % |
| 10 knocks per session | 98 % | 96 % | 88 % |
| 2 % of the data lost | 98 % | 96 % | 88 % |
| Each push up to 6 dB louder or softer | 93 % | 96 % | 75 % |

### Limits

- **Two soft neighbours that sound alike**, such as foam and sponge, can share a number.
  There may be no pop between them, and the force hardly changes. Here the BOOT button
  helps.
- **A new layer gets a new number, even if the material was there before.** Cardboard
  between two layers of rubber is shown as 1, 2, 3. VA only repeats a number when the
  sound is clearly the same.
- **Apples and oranges as a whole** have not been tried yet, only the peel. An orange
  may well get more than one color: peel, white and flesh. If it should be one, switch
  off "Find layers inside one insertion".
- **The force is only known roughly.** The amplifier forgets a constant force within
  0.1 s, and VA has to add up what is left. Small errors add up, too. The longest contact so
  far lasted 12 seconds; in a much longer one the end may be noticed too early or too late.
- **A signal that is too strong for the converter** is lost. In the first real
  recordings this was up to 1.3 seconds per insertion (black marks in the picture).
- **Handling noise** and pulling the needle out can be shown as a tissue. If such a
  sound comes early in a session, it can even make two similar tissues share one
  number: press "New session", and turn the needle in the air less.
- **Without the force** (a WAV file, another sensor): one material alone gets a second
  number in about a third of the sessions, mostly for a short piece. And with a robot
  whose motor is almost as loud as the tissue, most of the contact is missed.
- **A tissue that whistles** at one fixed pitch for several seconds would be taken for a
  machine, and the tone would be removed (`TONE_FIND`). In no recording so far did a tissue
  do that.
- **A steady tone** that starts with the contact and lasts 10 seconds is taken for a
  machine and shown as quiet from then on, unless VA feels the needle touching.
- The hum filter also takes away part of the tissue sound right at the multiples of
  50 Hz. A pure tone within about 5 Hz of such a multiple is taken for hum.

### How the present version came about

After each test the program was improved and then tested again. The mix of materials
was not the same each time. Up to test 4 every test used *new* recordings.

| Test | Sessions | What had changed | Two materials: insertions / quiet / number |
|---|---|---|---|
| 1 | 114 | First version | 81 % / 88 % / 80 % |
| 2 | 157 | Clustering rebuilt: whole insertions are compared, second look at every pause | 91 % / 93 % / 90 % |
| 3 | 299 | Fainter contact is heard | 98 % / 88 % / 98 % ² |
| 4 | 299 | Contact a little stricter again; gentle starts and machines handled | 98 % / 92 % / 98 % ² |
| 5 | 299, the same as in test 4 | First real recordings: new hum filter, slow force removed, spectral gate, layers | 98 % / 96 % / 80 % ² |
| 6 | The same again | Real recordings with marked layers: static filter, three denoisers, force, pops | 97 % / 96 % / 79 % ² |
| 7 | 221 new mixtures | 39 live methods compared; sliders replaced by automatic ones; filter for machine tones; borders by button | The clustering by sound stayed the same |
| 8 | [See above](#the-first-three-methods-in-the-app) | The five best methods in the app, with a list to switch; the gain slider is back | VA gives exactly the same colors as before |
| 9 | 200 in three separate sets | VA learns how uneven the layers are; two redundant methods removed; 16 parameters searched again at the same time | False borders: 190 → 144. Real borders: 163 → 159. The searched parameters were better only where they had been searched, so they were not used |

² Without the pairs of pork, which tests 1 and 2 include.

**Already tried, and not better**

- *Other methods and mixtures:* 37 other live methods, votes of two to five of them, and
  picture features inside VA's own comparison ([see above](#the-big-comparison-39-live-methods)).
- *Clustering, test 9:* a hint from the Bayesian method to VA where a new layer could begin
  (the marked recordings fell from 95 % to 86 %) · 16 parameters searched again by chance: the
  winner was 0.5 points better on the practice part and 1 point worse on other recordings.
- *Clustering, test 7:* a proof for borders that adapts itself to the recording · more
  readiness for a new tissue right behind a border · telling VA the number of tissues (+1 %) ·
  a yardstick learned anew from every recording · yardsticks measured on known materials
  (help only for these materials) · other ways to join groups (average and complete
  linkage, spectral and correlation clustering, variational Bayes) · the rhythm of the sound
  over time (±1 %) · ten versions of VA that vote (+0.2 to +0.7 %) · keeping the tissues from
  one recording to the next · loudness compared with the push · the trembling of the force ·
  the codes of the old TESPAR method, fractal analysis (DFA).
- *Clustering, before:* learning during the session how much one tissue varies · asking whether
  two groups stand clearly apart from their neighbours · more proof for the second tissue
  · a bonus for tissues that are already known · cutting every insertion again when it
  has ended · tuning all similarity values (helps only the materials it was tuned on) ·
  smoothing the gate of the clustering over time · deciding about contact with gated
  levels (false contact in the air) · contact thresholds below 9 dB (the same) · a lower
  threshold for a contact that is already running · weighting the common center by the
  length of the insertions, or using the median · removing early faint contacts once the
  threshold has risen · a drop of the force as a sign of a new layer (no better) ·
  letting silent moments count less when there is no force (worse with public recordings).
- *Denoising:* the usual wavelet denoising, which judges every single number on its own
  (five versions of it; in the best ones faint crackle comes out 1 dB worse, and 6 to
  10 dB more static is left in the air) · the logarithmic form of the Wiener filter
  (worse) · a small neural network (no better than the blocks of the wavelet method, and
  it would need training) · 4096 single corrections for the converter instead of 64 (no
  better).

---

## 7 Saved files

**Record** starts, **Stop** ends, **Save to folder…** writes a folder
`va_<date>_<time>`:

| File | Content |
|---|---|
| `raw_adc.npy` | The untouched numbers from the board at 80 kHz. **Best for a replay**: all filters run again |
| `signal.wav`, `signal.npy` | The signal after the hum filter, as the clustering hears it |
| `signal_clean.wav`, `signal_clean.npy` | The same after the denoising, as you see and hear it (only if "Denoise" is on) |
| `tissues.csv` | Start, end, duration and tissue of every stretch, as seen by the method that is chosen when you press Save. To save another method, too, choose it and press Save again |
| `labels.csv` | Your labels, if there are any: start, end and tissue (T1, T2 …). Keep it next to the recording: a replay shows it, and `improve.py` uses it. You may correct it in a spreadsheet program |
| `marks.csv` | Times of the BOOT-button marks, if there are any. Keep it next to `raw_adc.npy`: a replay shows and uses them |
| `timeline.png` | What you saw: your labels, below them the signal in tissue colors, and the wavelet. The title names the method |
| `scalogram.png`, `scalogram.csv` | The wavelet picture and its numbers |
| `fft.png`, `fft.csv` | Average spectrum |

---

## 8 Changing the code

**Run the tests after every change** (about four minutes):

```bash
python -m pytest tests
```

| You want to… | Look here |
|---|---|
| add another clustering method | `tissue_methods.py`. If it only needs a new way to find borders: write a class like `Cusum` in `border_finders.py`, make a `LayerMethod` with it in `TissueMethods.__init__`, add its name to `METHODS`, and a text to `METHOD_TEXT` in `tissue_panel.py` |
| know whether your change is better | `python improve.py --check` before and after it, with your labeled recordings |
| replace VA itself | `TissueTracker` in `tissue_tracker.py`. `step()` gets the 26 band levels of one frame, whether the converter was at its limit, and the slow part of the signal (`None` if nobody knows it). `labels` is the result: −1 unknown, 0 quiet, 1… tissue. `press()` is called when somebody has pressed BOOT. The other methods read the contact from it (`newest`, `insertion`, `ended`, …) |
| change how VA feels the needle | `NeedleForce` in `needle_force.py` |
| use other sound features | `FeatureExtractor.process()` in `tissue_features.py` |
| add another denoising method | Copy `wiener_filter.py` and change `_look()` (what is there to learn about static?) and `_clean()` (what is left of a piece?). Then add its name to `METHODS` and `make_denoiser()` in `denoise.py`, and to `DENOISE_TEXT` in `main_window.py` |
| read another sensor | Write a class like `NeedleUsb` that calls `store.write(samples, name)` with values between −1 and 1 at 40 kHz. With `slow=` (the same signal before the high-pass) VA can feel, too |
| add another live plot | `timeline_view.py`; ask `clean.read(a, b)` for samples (or `store.read(a, b)` for the ones before the denoising) and `tissue.labels_at(samples)` for tissues |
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
| Urrutia et al. 2025, [Needle puncture detection using vibroacoustic sensing in layered phantoms](https://doi.org/10.1515/cdbme-2025-0329) | Entering another layer can be heard: a pop when the needle breaks through, and another sound afterwards. Both are signs of a "new layer" in VA |
| Seibold et al. 2021, [Real-time acoustic sensing and artificial intelligence for error prevention in orthopedic surgery](https://doi.org/10.1038/s41598-021-83506-4) | A live answer within about 140 ms is useful in practice. VA shows everything after about 150 ms, or 120 ms with "Denoise" off |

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
| Boll 1979, [Spectral subtraction](https://course.ece.cmu.edu/~ece491/homework/Boll79.pdf) | Learn the background while nobody speaks, subtract it afterwards. In VA: from the 26 bands of the clustering |
| Sainburg & Zorea 2025, [Noisereduce](https://doi.org/10.1038/s41598-025-13108-x) | Spectral gating: a threshold for every frequency, and a smoothed mask. In VA: denoising method "gate", but live |
| Donoho & Johnstone 1994, [Ideal spatial adaptation by wavelet shrinkage](https://doi.org/10.1093/biomet/81.3.425) | Wavelet denoising: split into wavelet bands, and turn down whatever is not louder than the noise. VA: method "wavelet" |
| Yu, Mallat & Bacry 2008, [Audio denoising by time-frequency block thresholding](https://www.di.ens.fr/~mallat/papiers/AudioBlock.pdf) | Judge whole blocks instead of single numbers: no chirping, and faint sounds survive. VA: method "wavelet", with one short and one long block |
| Ephraim & Malah 1984, [Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator](https://doi.org/10.1109/TASSP.1984.1164453) | Carry over what the piece before said about the static. VA: `WIENER_MEMORY` of the method "wiener" |
| [Kalman notch filter for power-line interference](https://doi.org/10.1109/AISP.2012.6313817), 2012 | Follow the hum with a Kalman filter. In VA: one per overtone, with the noise measured all the time |
| Gravitational-wave detectors: [removing lines, 2024](https://arxiv.org/html/2412.01058v1), [2025](https://arxiv.org/html/2509.20658v3) | A tone from a machine keeps its frequency exactly. Follow its size and phase and subtract it: `tone_filter.py` |

### The other methods in the app

| Source | Where it is used |
|---|---|
| Dempster, Petitjean & Webb 2020, [ROCKET: exceptionally fast and accurate time series classification using random convolutional kernels](https://arxiv.org/abs/1910.13051) | Random filters: method 3. The original works on a time series and has a trained classifier at the end; here the filters slide over the wavelet picture, and nothing is trained with labels |
| Wiskott & Sejnowski 2002, [Slow feature analysis: unsupervised learning of invariances](https://doi.org/10.1162/089976602317318938) | How the 7 picture numbers were chosen without labels |
| Adams & MacKay 2007, [Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742) | Method 4 |
| Page 1954 (CUSUM, see above) | Borders of methods 1 and 3 |

### Live methods VA was compared with

Own implementations after these sources. Where there is no link, only author and year are
given.

| Family | Methods and sources |
|---|---|
| Change points | CUSUM: Page 1954 (above) · Bayesian: Adams & MacKay 2007 · [ClaSS](https://arxiv.org/html/2310.20431v3) · self-similarity: Foote 2000 · NEWMA: Keriven et al. 2020 · overview: [TSB-SEG](https://arxiv.org/pdf/2611.03039) |
| Hidden Markov models | [online EM](https://arxiv.org/pdf/0908.2359) · [sticky HDP-HMM](https://arxiv.org/pdf/0905.2592) · [streaming HMM](https://arxiv.org/html/2604.09208v1) |
| Stream clustering | DenStream, DBSTREAM, BIRCH, EDMStream, pcStream, k-means, mixtures: overviews [1](https://arxiv.org/abs/2007.10781), [2](https://link.springer.com/article/10.1186/s41044-016-0011-3), [3](https://www.mdpi.com/2504-2289/2/4/32) · ART: Carpenter & Grossberg 1987 · GWR: Marsland et al. 2002 · Chinese Whispers: Biemann 2006 |
| Image methods on the wavelet picture | ROCKET: Dempster et al. 2020 · HOG: Dalal & Triggs 2005 · local binary patterns: Ojala et al. 2002 · texture: Haralick 1973 · Mumford & Shah 1989 · Felzenszwalb & Huttenlocher 2004 · [spectrogram as an image](https://link.springer.com/doi/10.1186/s13636-020-00175-3) |
| Needles and tissue | [events at tissue borders](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12476320/) · [layers from force](https://link.springer.com/doi/10.1007/978-3-540-30136-3_15) · [clustering of vibro-acoustic features](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10708300/) |
| Other fields | brain electrodes: [entering and leaving a region](https://cris.huji.ac.il/en/publications/stop-border-ahead-automatic-detection-of-subthalamic-exit-during/) · soil layers: [wavelet maxima](https://escholarship.org/content/qt2bx8311x/qt2bx8311x.pdf?t=ry36po), [joining neighbours](https://strathprints.strath.ac.uk/88644) · ground types under a robot: [clustering of vibrations](https://cim.mcgill.ca/~MRL/pubs/philg/IcraRod2009.pdf) |

No published *unsupervised* live method for needle sounds turned up in the
search. Live work on needles so far uses trained networks, for example
[for biopsy needles](https://arxiv.org/pdf/2409.04761).

### Public recordings used for the tests

| Recordings | Licence |
|---|---|
| [VibroNav](https://huggingface.co/VibroNav): needle into zucchini, chicken, pork loin, pork liver, pork fat, gelatine and other meat, by hand and by a robot arm | CC BY-NC 4.0 (not for commercial use) |
| [Wet foam](https://huggingface.co/datasets/Martiii3/NeedleInsertionVibroacousticDataset) | CC BY 4.0 |

Methods 2 and 4 contain no training data; the recordings were only used to
choose the standard values and to measure the results in section 6. The fixed numbers in
`picture_tables.npz` (method 3) were computed from half of the recordings, public and
own ones, without telling which tissue was where. Because VibroNav is among them, its licence
matters if you want to use this method commercially. `vact_tables.npz` (method 1) was computed only from 11
of your own recordings, also without telling which tissue was where. The demo file and the
picture at the top were made from VibroNav recordings (details in
`demo/ABOUT.txt`).
