# Mygo2_robot
## Fixes for "scratching paper then leather fails" (v1.2)

### offline/needle_tissue_classifier.py + needle_tissue_dsp.py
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
