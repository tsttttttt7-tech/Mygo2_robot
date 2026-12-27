# Needle tissue classifier

**For inserting the needle, `vact/` is the base now.** It also feels the force of the hand and can be taught names
(`vact/README.md`). Zucchini / chicken demo: 8 of 8 live. Simulated scratching, clearly different materials: 64 %, so for
scratching stay with `needle_live.py`. The table below compares the two programs before it.

Both are for the firmware `needle_usb_v6.ino`, both checked on Python 3.14:

| | `8hours va/` | `needle_live.py` |
|---|---|---|
| Best for | **inserting** the needle (in, pause, out) | **scratching** materials you can teach first |
| Teaching | none, finds tissues by itself | press 1, 2 ... and scratch 6 s |
| Real recording (8 insertions, zucchini / chicken) | 8 of 8 after its second look (6 of 8 live) | taught with 4: the other 4 right in all 36 splits. AUTO: finds only one tissue |
| Simulated scratching, clearly different materials | 77 % right | AUTO 96 %, taught 99.8 % |

Neither has been tried with the real board yet. How to start 8hours VA: see `8hours va/README.md`.

## needle_live.py

![Pipeline of needle_live.py](docs/needle_live_pipeline.png)

pip install numpy scipy matplotlib pyserial
    python needle_live.py            # live from the board
    python needle_live.py --demo     # try the screen without the board

1. Hold the needle still in the air for 1 s.
2. Press **1** and scratch the first material until the bar is full (6 s of contact). Press **2** for the second, and so on.
3. Scratch anything: the big tile names it. The teaching is saved in `needle_tissues.npz` for next time.

With nothing taught it runs in AUTO mode and finds tissues by itself (less accurate).
Every session is saved in `recordings/`: raw 80 kHz wav, segments csv, picture.

Simulated test (`python tests/test_needle_live.py`; random materials not used for tuning, NOT real recordings):

| mode | materials | correct | decision time |
|---|---|---|---|
| taught | clearly different (6 dB) | 99.8 % | 0.12 s |
| taught | similar (4 dB) | 98 % | 0.15 s |
| taught | almost the same (2.5 dB) | 92 % | 0.21 s |
| auto | clearly different (6 dB) | 96 % | - |
| auto | similar (4 dB) | 79 % | - |

`needle_classify.py`, `live/live_v1.2.py` (also needs `test_v3.py` in the same folder) and `offline/` are the older programs.

---

# Mygo2_robot
## Fixes for "scratching paper then leather fails" (v1.2)

### offline/needle_tissue_classifier.py + needle_tissue_dsp.py

![Pipeline of the offline classifier](offline/pipeline.png)

- **No-contact gate (main fix).** Windows with no contact, such as the still needle or lifts between strokes, were always made into their own cluster. That cut every tissue into dozens of pieces. They are now labelled `No_contact` and left out of clustering and smoothing.
- **DWT "denoise" turned off.** It zeroed every band with less than 1 % of the energy, which deleted the weak high-frequency bands where paper and leather differ.
- **Short pieces merged.** Pieces shorter than 0.3 s go into their neighbour (`MIN_SEG_SEC`). Tissues are numbered in order of appearance.
- **AR-pole bug fixed** in the dsp file. It used `np.roots([1, 1, a1..])`; it now uses `np.roots(a)`.
- Always pass `--k-range 2 5` or `--k N`. Without it the program stops and waits for typed input.

Test: 20 synthetic scratching files (`make_scratch.py`, k chosen automatically):

| method | crossings found | extra changes, before → after |
|---|---|---|
| Handcrafted-19 | 30/30 | 511 → 0 |
| CWT-Enhanced | 27/30 → 30/30 | 507 → 0 |
| CWT-13feat | 30/30 | 1113 → 7 |

### live/live_v1.2.py (from live_v1.1)
- Each tissue now learns its own normal variation. Before, there was one shared variation, so the rough paper strokes looked "new" and the tool kept flipping between tissues.
- AIR stays strict (`WOBBLE_DB`). Touched tissues get `TEXTURE_WOBBLE_DB = 1.25`.
- On the 20 scratching files: crossings found 30/30, false changes 61 → 26. The 3 real recordings give the same result as before.
- Trade-off on the synthetic "3 similar tissues" test: found 79 % → 61 %. Set `TEXTURE_WOBBLE_DB = 1.0` for the old behaviour.

## needle_listen.py: hear the needle live
Plays the piezo from the board (needle_usb_v6.ino) on your speakers or headphones. Nothing else runs: no classifier, no window.

    pip install pyserial numpy scipy sounddevice
    python needle_listen.py --hum 50 --gain 20       # add --save to also record a wav
