"""Every setting of the VA platform, in one place.

This file contains only numbers and does no work; all other files read their
settings from here. Change a value, save, start the app again.

    1  Needle sensor (USB cable)
    2  Time axis and synchronisation
    3  Sound
    4  Wavelet picture
    5  Tissue clustering
         5a  sound -> numbers
         5b  quiet or contact?
         5c  which tissue?
         5d  new layer inside one insertion?
         5e  what counts as "different"?
    6  Replay of recordings

README.md explains every group and says which value to change for which
problem.
"""

# ======================================================================
#  1  NEEDLE SENSOR (USB cable, ESP32-S3 with needle_usb_v6.ino)
# ======================================================================
USB_PORT = None            # None = find the board by itself, or e.g.
#                            "COM5" (Windows), "/dev/cu.usbmodem1101" (Mac)
USB_AUTOCONNECT = True     # True = start listening as soon as the app opens
USB_SAMPLE_RATE = 80000    # samples/s the board sends; must equal FS in the .ino
USB_DECIMATE = 2           # low-pass, then keep every 2nd sample: 80 -> 40 kHz
USB_FULL_SCALE_MV = 1500.0 # a swing of +-this many millivolts is drawn as +-1.0
USB_HIGHPASS_HZ = 20.0     # removes the constant voltage of the amplifier
MAINS_HZ = 50.0            # power-line hum: 50 or 60 Hz (the Americas), or None =
#                            do not remove it. The filter finds the exact value

SAMPLE_RATE = USB_SAMPLE_RATE // USB_DECIMATE     # everything below runs at this

# ======================================================================
#  2  TIME AXIS AND SYNCHRONISATION
# ======================================================================
VIEW_SEC = 8.0             # visible time span (s)
VIEW_DELAY_MS = 120.0      # everything (sound, signal, wavelet, tissue) is shown
#                            this long after it happened. The wavelet needs ~51 ms
#                            of "future" and the clustering uses the rest to be
#                            surer. Lower = more direct, higher = fewer corrections
SCREEN_HZ = 30             # redraws per second
VIEW_MIN_RANGE = 0.02      # the amplitude axis never zooms in closer than +-this
STORE_SEC = 60.0           # how much of the past stays in memory (s)

# ======================================================================
#  3  SOUND
# ======================================================================
OUTPUT_DEVICE = None       # None = system default, or an exact device name from
#                            the list that main.py prints at the start
AUDIO_GAIN_DB = 12.0       # start position of the volume slider (dB)
AUDIO_BLOCK = 512          # samples per block for the sound card. Crackling:
#                            increase (1024, 2048)
AUDIO_RESYNC_MS = 80.0     # if sound and picture are further apart than this,
#                            the sound jumps back into place
AUDIO_MAX_STEER = 0.05     # largest change of playback speed used to stay in
#                            step with the sensor (0.05 = 5 %)

# ======================================================================
#  4  WAVELET PICTURE (Morse wavelet)
# ======================================================================
WAVELET_ON = True          # shown when the app opens
WAVELET_GAMMA = 3.0        # wavelet shape: symmetry (3 = most symmetric)
WAVELET_BETA = 20.0        # wavelet length: higher = sharper frequency,
#                            blurrier time
WAVELET_VPO = 10           # picture rows per octave
WAVELET_FREQ_LIMITS = (80.0, 12000.0)     # lowest and highest frequency (Hz)
WAVELET_COL_MS = 5.0       # width of one picture column (ms)
WAVELET_SUB = 4            # points averaged per column (more = no pop is missed)
WAVELET_SUPPORT = 0.6      # the lowest notes need the longest look into the future.
#                            0.6 cuts off the faint ends of their wavelets: the
#                            wait is 51 ms instead of 85 ms (1.0 = nothing cut)
WAVELET_DB_FLOOR = 60.0    # range of the colors (dB): this far below the loudest
#                            point = darkest color
WAVELET_FADE_DB_S = 6.0    # how fast the brightness recovers after a loud event
#                            (dB per second)
WAVELET_MIN_TOP_DB = -50.0 # the brightest color never stands for less than this,
#                            so that plain sensor noise stays dark
WAVELET_CMAP = "jet"       # any matplotlib color map: "jet", "turbo", "viridis"...

# ======================================================================
#  5  TISSUE CLUSTERING (unsupervised, live)
# ======================================================================
TISSUE_MAX = 8             # most tissues in one session (1-8, 8 colors exist)
TISSUE_SENSITIVITY = 0.0   # start position of the slider "fewer <-> more tissues"
#                            in the window: -3 ... +3
CONTACT_SENSITIVITY = 0.0  # start position of the slider "only clear <-> also faint
#                            contact" in the window: -3 ... +3

# --- 5a  sound -> numbers -------------------------------------------------
TISSUE_FRAME_MS = 10.0     # one decision every 10 ms
TISSUE_WINDOW_MS = 32.0    # sound looked at for one decision
TISSUE_BANDS = 26          # number of frequency bands
TISSUE_FREQ_LIMITS = (80.0, 12000.0)      # lowest and highest band (Hz)
TISSUE_HIGHPASS_HZ = 75.0  # hand movements and cable rumble below this are ignored
TISSUE_FLOOR_DB = -75.0    # fainter sounds never count. The needle board's own noise
#                            is at about -60 dB, so this only matters when a very
#                            clean recording is replayed

# --- 5b  quiet or contact? --------------------------------------------------
QUIET_LEARN_MS = 350.0     # the needle must be still in the air this long after
#                            the start, to learn what quiet sounds like
QUIET_MARGIN_DB = 9.0      # contact must make some region of the spectrum (3
#                            neighbouring bands) at least this much louder than
#                            quiet ...
CONTACT_TIMES = 2.5        # ... and at least this many times as much as this region
#                            flickers anyway while it is quiet.
#                            Contact is missed: lower both. False contact while the
#                            needle is only held or moved in the air: higher.
#                            (The slider in the window changes both together)
CONTACT_AVERAGE_MS = 70.0  # the sound is averaged over about this long before it is
#                            compared with quiet. Longer = fainter tissue is heard,
#                            but later
CONTACT_FALL_DB = 3.0      # this average never stays more than this above the
#                            newest sound, so the end of a contact is noticed soon
CONTACT_END_MS = 30.0      # averaging makes the end of a contact look this much too
#                            late; it is moved back
CONTACT_SHARE = 0.4        # Once insertions have been heard, contact must stand out by
#                            this share of what they usually do (insertions rise
#                            by 30 dB: contact needs 12 dB). Faint tissues next to
#                            loud ones are missed: lower. 0 = switched off
CONTACT_MARGIN_MAX_DB = 15.0   # ... but never more than this is asked for
CONTACT_VOTES = 8.0        # votes needed to switch between quiet and contact.
#                            Lower = faster, higher = fewer false alarms
CONTACT_VOTE_LIMIT = 2.5   # most votes a single frame can give, so that one
#                            knock cannot decide alone (8.0 / 2.5 = 4 frames)
QUIET_MIN_FLICKER_DB = 1.5 # quiet is never taken to be steadier than this
QUIET_ADAPT = 0.02         # how fast "quiet" follows when it gets quieter (share per
#                            frame, only while it is quiet)
QUIET_ADAPT_UP = 0.005     # ... and when it gets louder. Slower, because it could be
#                            an insertion that begins gently
QUIET_ADAPT_NEAR = 0.1     # just below the contact threshold only this share of
#                            QUIET_ADAPT_UP is left. 1 = always the full speed
QUIET_FLICKER_ADAPT = 0.003    # how fast the learned flicker follows (per frame)
# Learning quiet again without being asked:
QUIET_LOWER_DB = 3.0       # this much quieter than "quiet" ...
QUIET_LOWER_MS = 200.0     # ... for this long: quiet had been learned wrongly
QUIET_EVEN = 1.25          # a sound that flickers less than this (1 = steady noise;
#                            0 switches this rule off) ...
QUIET_EVEN_DB = 2.0        # ... and in which nothing rises or falls by more than
#                            this ...
QUIET_EVEN_SEC = 3.0       # ... for this long is a fan or a motor, not a needle:
#                            it becomes the new quiet

# --- 5c  which tissue? --------------------------------------------------------
TISSUE_NEW = 0.3           # readiness to call something a NEW tissue.
#                            One tissue is split in two: lower (0.1).
#                            Two tissues get the same number: higher (0.5-1.5)
TISSUE_EVIDENCE = 0.19     # how much one frame counts when comparing tissues
TISSUE_HOLD = 0.8          # advantage of the tissue already shown (no flicker)
TISSUE_SKIP_MS = 20.0      # the first touch is left out of the comparison
TISSUE_MIN_MS = 250.0      # a shorter contact (tap, click) cannot start a tissue
TISSUE_MIN_MATCH_MS = 100.0    # ... and below this it is not shown at all
TISSUE_MEMORY = 60         # number of last insertions regrouped at each pause

# --- 5d  new layer inside one insertion? ----------------------------------------
TISSUE_FIND_LAYERS = True  # True = the tissue may change while the needle goes
#                            deeper (skin -> fat -> muscle, peel -> pulp).
#                            False = every insertion gets exactly one tissue.
#                            There is a check box for this in the window
TISSUE_NEW_LAYER_PROOF = 18.0  # proof needed for "the needle entered another
#                            layer". Insertions are cut in two for no reason:
#                            higher (25)
TISSUE_CHANGE_INSIDE = 1.3 # how much the sound may change with depth inside one
#                            layer (1 = as much as between two insertions)
TISSUE_MIN_LAYER_MS = 300.0    # shortest layer that can be found

# --- 5e  what counts as "different"? ----------------------------------------------
# Two sounds are different tissues if they differ by MORE than one tissue varies
# by itself. These numbers describe both sides.
TISSUE_DIFFERENCE = 3.2    # expected distance between two tissues (dB)
TISSUE_VARIATION = 2.5     # expected change of ONE tissue between insertions (dB).
#                            One tissue is split in two: higher
TISSUE_RANGE_DB = 25.0     # bands this far below the loudest band count as silent;
#                            faint bands carry background noise, not tissue
TISSUE_LOUDNESS_WEIGHT = 0.35  # how much plain loudness says about the tissue
#                            (0 = only the "color" of the sound counts)
TISSUE_BAND_WIDTH_OCT = 2.0    # width of the spectral differences that count
#                            (octaves); narrow peaks are not a tissue property
TISSUE_DIMS = 7            # number of independent sound properties compared
TISSUE_PUSH_DB = 2.0       # usual loudness change from pushing harder or faster
#                            (dB). By hand, one tissue still gets two numbers when
#                            you push differently: 3. A robot with constant speed: 1
TISSUE_RIDGE_DB = 0.7      # size of the needle's own resonance, which slides up and
#                            down with depth and says nothing about the tissue (dB)
TISSUE_RIDGE_WIDTH_OCT = 0.85  # ... and its width (octaves)
TISSUE_WOBBLE_LOUDNESS_DB = 2.7    # random change from frame to frame: loudness (dB)
TISSUE_WOBBLE_SHAPE_DB = 2.7       # random change from frame to frame: color (dB)

# ======================================================================
#  6  REPLAY OF RECORDINGS
# ======================================================================
REPLAY_PACKET_MS = 10.0    # a recording is fed in in pieces of this length
