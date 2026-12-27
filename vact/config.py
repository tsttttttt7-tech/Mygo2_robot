"""Every setting of the VA platform, in one place.

This file contains only numbers and does no work; all other files read their
settings from here. Change a value, save, start the app again.

    1  Needle sensor (USB cable)
         1a  the board and its signal
         1b  static of the converter
         1c  steady tones of machines
    2  Time axis and synchronisation
    3  Sound
    4  Wavelet picture
    5  Tissue clustering
         5a  sound -> numbers
         5b  contact: feel the needle
         5c  contact: hear it
         5d  which tissue?
         5e  new layer inside one insertion?
         5f  what counts as "different"?
         5g  method 3 "ROCKET picture filters"
         5h  method 4 "Bayesian change points"
         5i  method 1 "VACT"
    6  Denoising of picture and sound
         6a  "wavelet": wavelet bands, judged in blocks of time
         6b  "gate": spectral gating
         6c  "wiener": Wiener filter
    7  Replay of recordings
    8  Labels

README.md explains every group and says which value to change for which
problem.
"""

# ======================================================================
#  1  NEEDLE SENSOR (USB cable, ESP32-S3 with needle_usb_v6.ino)
# ======================================================================
# --- 1a  the board and its signal -----------------------------------------
USB_PORT = None            # None = find the board by itself, or e.g.
#                            "COM5" (Windows), "/dev/cu.usbmodem1101" (Mac)
USB_AUTOCONNECT = True     # True = start listening as soon as the app opens
USB_SAMPLE_RATE = 80000    # samples/s the board sends; must equal FS in the .ino
USB_DECIMATE = 2           # keep every 2nd sample after the low-pass: 80 -> 40 kHz
USB_FULL_SCALE_MV = 1500.0 # a swing of +-this many millivolts is drawn as +-1.0
USB_HIGHPASS_HZ = 75.0     # everything below is removed: the constant voltage of
#                            the amplifier, and the slow force of the hand, which
#                            was 8 to 80 times bigger than the sound of the tissue
USB_HIGHPASS_ORDER = 4     # how steeply: 6 dB per octave for each step
MAINS_HZ = 50.0            # power-line hum: 50 or 60 Hz (the Americas), or None =
#                            do not remove it. The filter finds the exact value

SAMPLE_RATE = USB_SAMPLE_RATE // USB_DECIMATE     # everything below runs at this

# --- 1b  static of the converter ---------------------------------------------
# Works on the numbers from the board, before everything else. So picture, sound
# and clustering all get less static, and also while the needle touches.
STATIC_JUMP = 3.0          # a single sample that is this many steps away from the
#                            smooth line through its neighbours is a mistake of the
#                            converter and is replaced. 0 = never replace
STATIC_LOUD = 4.0          # ... and this many times as far away as the samples around
#                            it usually are, so that loud crackle is not taken for
#                            a mistake
STATIC_LOWPASS_HZ = 14000.0    # everything above is removed: the needle makes no
#                            sound there, only the converter does
STATIC_STEPS = (           # the steps of the converter are not even. Error of each
#                            step; repeats every 64 steps. Belongs to ONE board:
#                            learn_steps.py measures it for another one. None = off
    3.07, 0.01, -0.24, -1.58, -1.05, -1.50, -1.64, -1.48,
    -1.27, -1.15, -0.90, -0.79, -0.58, -0.47, -0.22, -0.21,
    -0.14, -1.57, -1.95, -2.00, -1.80, -1.70, -1.47, -1.36,
    -1.15, -1.02, -0.79, -0.63, -0.36, -0.24, 0.07, 0.13,
    0.29, -1.37, -1.51, -1.63, -1.41, -1.15, -0.77, -0.54,
    -0.25, 0.06, 0.43, 0.66, 1.08, 1.32, 1.75, 1.92,
    2.16, 0.60, 0.35, 0.37, 0.76, 1.02, 1.33, 1.52,
    1.74, 1.88, 2.10, 2.26, 2.51, 2.63, 2.92, 2.92,
)

# --- 1c  steady tones of machines -----------------------------------------------
# A hard disk, a fan or a motor on the same table shakes the needle with a tone of
# fixed pitch as soon as it touches. Such tones are taken out of everything.
TONES_HZ = (119.08,)       # tones that are known from the start (Hz, as the board
#                            sees them), or () = none. A tone that is not there costs
#                            nothing. This one is a machine near the first test table
#                            with 7200 turns per minute, probably a hard disk
TONE_FIND = True           # find other steady tones by itself, after about 3 s of
#                            contact. A tissue that really whistles: False
TONE_CHANGE = 0.05         # how much a tone may change within 25 ms (0.05 = 5 %).
#                            Pops leave a short hum behind: lower (0.02)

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
VIEW_SPIKES = 0.01         # this share of the picture may stick out of the amplitude
#                            axis, so that a single pop does not squeeze everything
#                            else to a thin line (0 = never)
STORE_SEC = 60.0           # how much of the past stays in memory (s)

# ======================================================================
#  3  SOUND
# ======================================================================
OUTPUT_DEVICE = None       # None = system default, or an exact device name from
#                            the list that main.py prints at the start
# The gain changes only what you hear, never the analysis or the saved signal.
AUDIO_GAIN_DB = 30.0       # position of the gain slider when the app opens (dB)
AUDIO_GAIN_RANGE_DB = (-20, 50)       # both ends of the slider (dB)
AUDIO_AUTO = False         # True = "Auto" is checked when the app opens: the gain sets
#                            itself (auto_volume.py). The other AUDIO_... values down to
#                            AUDIO_GAIN_LIMITS_DB only count then
AUDIO_LOUD_DB = -14.0      # the louder moments of a tissue are brought to this level
#                            (dB, 0 = the most the sound card can do). Everything is
#                            too quiet: -10. Too loud: -20
AUDIO_MOST_DB = -8.0       # pops and knocks are turned down in time so that they are
#                            not louder than this
AUDIO_REMEMBER_SEC = 5.0   # so much sound (without silence) decides about the volume.
#                            Longer = steadier, shorter = adapts faster
AUDIO_RISE_DB_S = 12.0     # the volume goes up at most this fast (dB per second)
AUDIO_STICKS_OUT_DB = 8.0  # only sounds this much above the background decide
AUDIO_GAIN_LIMITS_DB = (0.0, 50.0)        # lowest and highest gain it may choose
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
TISSUE_METHOD = "vact"     # chosen when the app opens: "vact", "va", "rocket" or "bayes".
#                            There is a list for this in the window. All four run all
#                            the time, so you can switch at any moment
TISSUE_MAX = 8             # most tissues in one session (1-8, 8 colors exist)
TISSUE_SENSITIVITY = 0.0   # -3 = far fewer tissues ... +3 = far more. One tissue got
#                            two numbers: lower. Two tissues share a number: higher
CONTACT_SENSITIVITY = 0.0  # only without the force (5c): -3 = only very clear contact
#                            ... +3 = very faint contact, too

# --- 5a  sound -> numbers -------------------------------------------------
TISSUE_FRAME_MS = 10.0     # one decision every 10 ms
TISSUE_WINDOW_MS = 32.0    # sound looked at for one decision
TISSUE_BANDS = 26          # number of frequency bands
TISSUE_FREQ_LIMITS = (80.0, 12000.0)      # lowest and highest band (Hz)
TISSUE_HIGHPASS_HZ = 75.0  # hand movements and cable rumble below this are ignored
TISSUE_FLOOR_DB = -75.0    # fainter sounds never count. The needle board's own noise
#                            is at about -60 dB, so this only matters when a very
#                            clean recording is replayed

# --- 5b  contact: FEEL the needle --------------------------------------------
# The slow part of the signal is the force of the hand. Only the needle board
# delivers it (live, or in raw_adc.npy). It decides about contact, because it is there
# in silent materials, too. All values in millivolts at the converter.
CONTACT_BY_FORCE = True    # False = decide by the sound alone (5c)
# Nothing has to be set by hand: VA learns how much the force moves while the needle is
# in the air and asks for clearly more than that.
TOUCH_TIMES = 5.0          # contact = the force moves this many times as much as usual
#                            in the air. Moving the needle in the air is shown as a
#                            tissue: higher (7). Soft contact is missed: lower (4)
TOUCH_MV = 20.0            # ... but at least by this much, however calm the hand is
TOUCH_MOST_MV = 225.0      # ... and more than this is never asked for. Usual within
#                            TOUCH_WINDOW_MS: 6-55 in the air, 120-1300 in contact
TOUCH_LEARN_MS = 500.0     # the first moments (needle in the air) are for learning
TOUCH_WINDOW_MS = 250.0    # shorter = the end of a contact is seen sooner, but a very
#                            calm hand is taken for air
TOUCH_DRIFT_MV = 30.0      # a constant offset smaller than this is not a force
FORCE_FORGETS_SEC = 0.104  # the amplifier forgets a constant force: after this time
#                            only 37 % of it is left. Belongs to the electronics
CONTACT_HEARD_VOTES = 60.0 # tissue that is too soft to be felt: a clear sound is
#                            enough, too, once it has collected so many votes (60 / 2.5
#                            per frame = 0.24 s at least). False contact in the air
#                            because of loud noise: higher (150)
QUIET_WAIT_SEC = 5.0       # the needle touches something at the start: wait this long
#                            at most for it to come into the air to learn quiet
# Is it pushed, or pulled out?
PUSH_MS = 120.0            # a new layer can only begin while the needle is pushed: on
PUSH_LEAST_MV = 100.0      # average over the last PUSH_MS, the slow signal must not have
#                            been further than this on the "pull" side (nor twice as far
#                            over twice that time)
PULL_SHARE = 0.35          # the force is below this share of its maximum ...
PULL_MS = 200.0            # ... for this long (or that long at the limit of the
#                            converter): the needle is being pulled out. The last tissue
#                            stays until it is in the air, and no new one is looked for
PULL_LEAST_MV = 1200.0     # ... only if the force has been larger than this before
PULL_AGAIN = 0.7           # above this share of the maximum again: pushed in again

# --- 5c  contact: HEAR it (no force known, or too soft to be felt) -------------
QUIET_LEARN_MS = 350.0     # the needle must be still in the air this long after
#                            the start, to learn what quiet sounds like
QUIET_MARGIN_DB = 9.0      # contact must make some region of the spectrum (3
#                            neighbouring bands) at least this much louder than
#                            quiet ...
CONTACT_TIMES = 2.5        # ... and at least this many times as much as this region
#                            flickers anyway while it is quiet.
#                            Contact is missed: lower both. False contact while the
#                            needle is only held or moved in the air: higher.
#                            (CONTACT_SENSITIVITY changes both together)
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
QUIET_EVEN_SEC = 10.0      # ... for this long is a fan or a motor, not a needle:
#                            it becomes the new quiet. (Smooth, soft material such
#                            as rubber can sound very even for several seconds)

# Only for WAV files without the force: hold on to VERY faint tissue (silicone, gelatine)?
CONTACT_HOLD_VOTES = 0.0   # 0 = off. 10 = a slow look at the whole spectrum decides, too,
#                            when a contact ends. Faint tissue is not lost any more, but
#                            if the background noise changes, pauses are shown as tissue
CONTACT_HOLD_FAINT = 0.45  # ... how faint: this many times the usual flicker of quiet

# --- 5d  which tissue? --------------------------------------------------------
TISSUE_NEW = 0.3           # readiness to call something a NEW tissue.
#                            One tissue is split in two: lower (0.1).
#                            Two tissues get the same number: higher (0.5-1.5)
TISSUE_EVIDENCE = 0.19     # how much one frame counts when comparing tissues
TISSUE_HOLD = 0.8          # advantage of the tissue already shown (no flicker)
TISSUE_SKIP_MS = 20.0      # the first touch is left out of the comparison
TISSUE_MIN_MS = 250.0      # a shorter contact (tap, click) cannot start a tissue
TISSUE_MIN_MATCH_MS = 100.0    # ... and below this it is not shown at all
TISSUE_MEMORY = 60         # number of last insertions regrouped at each pause
# The next four only count for contact that is felt (5b):
TISSUE_SILENT_DB = 3.0     # silence says nothing about the tissue: a moment that
#                            sticks out of the quiet by less than this counts almost
#                            nothing ...
TISSUE_CLEAR_DB = 10.0     # ... and from this on it counts fully
TISSUE_SILENT_WEIGHT = 0.005   # what a silent moment still counts
TISSUE_ORDER = 4.0         # the needle usually meets the tissues in the same order: an
#                            order that was never seen before needs this much more
#                            proof. Layers of one insertion wrongly get the number of
#                            an earlier one: higher. The same tissue gets a second
#                            number when it comes again: lower (3)

# --- 5e  new layer inside one insertion? ----------------------------------------
TISSUE_FIND_LAYERS = True  # True = the tissue may change while the needle goes
#                            deeper (skin -> fat -> muscle, peel -> pulp).
#                            False = every insertion gets exactly one tissue.
#                            There is a check box for this in the window
TISSUE_NEW_LAYER_PROOF = 3.0   # proof needed for "the needle entered another
#                            layer". Insertions are cut in two for no reason:
#                            higher (5). Layers are missed: lower (2.5)
TISSUE_CHANGE_INSIDE = 0.9 # how much the sound may change with depth inside one
#                            layer (1 = as much as between two insertions)
TISSUE_LEARN_BLOCKS = 30.0 # VA learns during the session how uneven the sound is inside
#                            the layers. In crackling layers it then takes a bigger
#                            change to be a border. The value above counts like so many
#                            blocks of listening. Learns faster: 10. Never: 0
TISSUE_LEARN_MS = 160.0    # ... length of such a block
TISSUE_LEARN_MOST = 60.0   # ... so many blocks are remembered (10 s of sound)
TISSUE_LEARN_TIMES = 4.0   # ... and a layer never counts as more than this many times
#                            as uneven as expected
TISSUE_MIN_LAYER_MS = 300.0    # shortest layer that can be found
TISSUE_EDGE_MS = 500.0     # ... and at the very beginning or end of an insertion,
#                            because touching down and coming out sound different, too
TISSUE_FLICKER_PIECES = 5  # so many layers in a row (or more) ...
TISSUE_FLICKER_MS = 650.0  # ... that are all shorter than this are not layers, but the
#                            single pops of one crackling layer: they are joined.
#                            0 = never join

# You can also TELL VA where a layer begins: press BOOT on the needle board when the
# needle enters it. From the first press in an insertion on, only your presses are
# borders there; insertions without a press are cut by VA as usual.
LAYER_BY_BUTTON = False    # True = a press is a border. False = it only draws a white
#                            line. There is a check box for this in the window
LAYER_PRESS_LATE_MS = 200.0    # people press this much too late ...
LAYER_PRESS_ABOUT_MS = 150.0   # ... give or take this much. Within that, sound and pops
#                            decide where exactly the border is

# A pop after silence = the needle breaks through into the next layer. Its proof is
# added to the proof from the sound. (Only for contact that is felt, 5b)
BREAK_SILENCE_MS = 800.0   # a pop is compared with the loudest moment of this long
#                            before it
BREAK_LEAST_DB = 10.0      # a pop sticks out of the quiet by at least this much ...
BREAK_JUMP_DB = 5.0        # ... and out of what was before by more than this
BREAK_PER_DB = 0.9         # proof for every dB above BREAK_JUMP_DB ...
BREAK_MOST = 8.0           # ... but never more than this. Every crackle starts a new
#                            tissue: lower (6) or BREAK_JUMP_DB higher (8). 0 = pops do
#                            not count
BREAK_SILENT_DB = 25.0     # it was louder than this before the pop: that was no silence,
#                            and the pop counts less (from 10 dB more on: nothing)
BREAK_MIN_HZ = 300.0       # loudness is measured above this frequency

# --- 5f  what counts as "different"? ----------------------------------------------
# Two sounds are different tissues if they differ by MORE than one tissue varies
# by itself. These numbers describe both sides.
TISSUE_DIFFERENCE = 4.2    # expected distance between two tissues (dB)
TISSUE_VARIATION = 3.0     # expected change of ONE tissue between insertions (dB).
#                            One tissue is split in two: higher
TISSUE_GATE_DB = 10.0      # spectral gating for the clustering: a band that is not
#                            louder than quiet is turned down by at most this.
#                            0 = no gating
TISSUE_GATE_OVER = 1.2     # ... after this many times the quiet power is taken away
TISSUE_RANGE_DB = 25.0     # bands this far below the loudest band count as silent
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
TISSUE_RUMBLE_DB = 16.0    # the lowest bands say little about the tissue: a
#                            vibrating table or a trembling hand changes them by
#                            this much (dB) ...
TISSUE_RUMBLE_WIDTH_OCT = 1.3  # ... and this fades out towards higher frequencies
#                            (to a third after so many octaves)
TISSUE_BAND_DB = 1.0       # every single band can be off by about this, no matter
#                            how long the sound is averaged (dB)
TISSUE_WOBBLE_LOUDNESS_DB = 2.7    # random change from frame to frame: loudness (dB)
TISSUE_WOBBLE_SHAPE_DB = 2.7       # random change from frame to frame: color (dB)

# ----------------------------------------------------------------------------------
# 5a to 5f belong to VA (method 2). The other methods take the contact, the gate and the
# weights from it, so 5a, 5b, 5c, TISSUE_GATE_*, TISSUE_SILENT_*, TISSUE_CLEAR_DB,
# TISSUE_MIN_MS, TISSUE_MIN_MATCH_MS and TISSUE_MAX count for all four.

# --- 5g  method 3: "ROCKET picture filters" --------------------------------------------
# 48 random filters look at the wavelet picture. Borders: a CUSUM test, or a pop.
PICTURE_MS = 400.0         # the wavelet picture of the last 0.4 s is described by numbers.
#                            Longer = steadier, but a new layer is seen later
PICTURE_LEVEL_MS = 1500.0  # bright or dark? The filters compare every point with the
#                            average of its band over this long
ROCKET_SCALE = 0.7         # how much differences count. Two tissues share a number:
#                            higher (1). One tissue gets two numbers: lower (0.5)
ROCKET_LIMIT = 2.0         # the sound may be this far away from the layer so far (squared,
#                            in units of its usual change) before votes are collected
ROCKET_VOTES = 40.0        # votes needed for a border. With a needle, the pop has mostly
#                            decided before; then LIMIT and VOTES change little
ROCKET_SMOOTH_MS = 400.0   # "the sound now" = average over about this long
ROCKET_MIN_LAYER_MS = 300.0    # shortest layer. Borders for no reason: higher (1000)
ROCKET_POP = 2.5           # a pop with more proof than this is a border by itself (the
#                            proof: BREAK_... in 5e). Layers are missed: lower (1.5).
#                            Borders for no reason: higher (5). 99 = never
ROCKET_NEW = 1.0           # readiness for a NEW tissue. Two tissues share a number: higher
#                            (3). One tissue gets two numbers: lower (0.1)
ROCKET_AGAIN = 20.0        # right after a border, the same tissue again needs this much
#                            more proof (20 = practically never)

# --- 5h  method 4: "Bayesian change points" ----------------------------------------------
# In every frame: "since when has this layer been going on?", all answers with their
# probabilities.
BAYES_CHANCE = 0.001       # how likely a new layer is in any one frame. Layers are missed:
#                            higher (0.01, but not more: then it finds nothing at all).
#                            Borders for no reason: lower (0.0001)
BAYES_EVIDENCE = 0.06      # how much one frame counts. Layers are missed: higher (0.1).
#                            Borders for no reason: lower (0.03)
BAYES_MEMORY_MS = 2500.0   # answers up to this long are kept apart, longer ones are one
BAYES_MIN_LAYER_MS = 500.0 # shortest layer. Borders for no reason: higher (1000)
BAYES_POP = 1.0            # a pop with more proof than this is a border, too. Borders
#                            for no reason: higher (2.5). 99 = never
BAYES_NEW = 1.0            # readiness for a NEW tissue. Two tissues share a number: higher
#                            (3). One tissue gets two numbers: lower (0.3)
BAYES_AGAIN = 20.0         # right after a border, the same tissue again needs this much
#                            more proof (20 = practically never, 3 = it happens)

# --- 5i  VACT: "Vibro-Acoustic Clustering of Tissue" ----------------------------------------
# The texture of the wavelet picture says which tissue it is. Borders: a CUSUM test on the
# texture, a pop, or a change of color. These values were chosen on the sessions of the
# comparison (docs/comparison_100.csv).
VACT_SCALE = 0.68          # how much differences count. Two tissues share a number:
#                            higher (1). One tissue gets two numbers: lower (0.5)
VACT_LIMIT = 0.9           # the sound may be this far away from the layer so far (squared,
#                            in units of its usual change) before votes are collected
VACT_VOTES = 19.0          # votes needed for a border. Layers are missed: lower (10).
#                            Borders for no reason: higher (40)
VACT_COLOR_LIMIT = 0.6     # the same two for the color of the sound. With a needle this one
VACT_COLOR_VOTES = 30.0    # hardly ever decides; it is there if ONLY the color changes
VACT_SMOOTH_MS = 540.0     # "the sound now" = average over about this long
VACT_SETTLE_MS = 400.0     # so long after a layer has begun, the texture still settles, and no
#                            votes are collected (a pop counts all the same)
VACT_MIN_LAYER_MS = 730.0  # shortest layer. Borders for no reason: higher (1200)
VACT_POP = 3.2             # a pop with more proof than this is a border by itself (the
#                            proof: BREAK_... in 5e). Layers are missed: lower (2).
#                            Borders for no reason: higher (6). 99 = never
VACT_NEW = 2.1             # readiness for a NEW tissue, live. Hardly matters: at the next
#                            pause VACT_LOOK_NEW decides
VACT_AGAIN = 7.3           # right after a border, the same tissue again needs this much
#                            more proof (20 = it practically never happens)
VACT_LOOK_NEW = 1.0        # the second look at every pause: readiness for a new tissue. Two
#                            tissues share a number: higher (6). One gets two: lower (0.5)
VACT_ORDER = 1.0           # second look: what it costs when the layers come in a new order

# ======================================================================
#  6  DENOISING OF PICTURE AND SOUND
# ======================================================================
# Changes only what you see and hear, never the tissue: the clustering has a gate of
# its own (TISSUE_GATE_DB in 5f). All methods learn the static while the needle is
# in the air.
DENOISE_METHOD = "wavelet" # chosen when the app opens: "wavelet", "gate", "wiener"
#                            or "off". There is a list for this in the window
DENOISE_LEARN_SEC = 2.0    # how slowly the learned static follows changes

# --- 6a  "wavelet": wavelet bands, judged in blocks of time ------------------
WDENOISE_DB = 40.0         # static is turned down by this much. The silence between
#                            the crackles sounds unnatural: 25
WDENOISE_STRENGTH = 4.0    # how clearly a block must be louder than static ever gets
#                            by chance. Static comes through: 6. Faint crackle is
#                            missing: 2.5
WDENOISE_SHORT_MS = 10.0   # short block, for single crackles
WDENOISE_LONG_MS = 40.0    # long block, for soft and steady friction
WDENOISE_VPO = 4           # wavelet bands per octave ...
WDENOISE_MIN_HZ = 80.0     # ... but no band is narrower than this
WDENOISE_WINDOW_MS = 25.6  # length of the pieces of sound it works on. Picture and
#                            sound come this much later

# --- 6b  "gate": spectral gating -----------------------------------------------
GATE_DB = 40.0             # whatever is not louder than static is turned down by
#                            this much. The sound seems chopped: 25
GATE_OPEN_DB = 7.4         # louder than static by this much = let it through.
#                            Faint crackle is missing: 5. Static comes through: 9
GATE_WINDOW_MS = 12.8      # length of the pieces of sound it looks at. Longer =
#                            finer in frequency, but pops get a "shadow" of static
GATE_SMOOTH_HZ = 800.0     # neighbouring frequencies open and close together
GATE_SOME = 0.27           # it begins to open if this share of the neighbours is
#                            loud ...
GATE_MOST = 0.74           # ... and is fully open at this share
GATE_RELEASE_MS = 50.0     # how slowly it closes. Chirping static ("musical
#                            noise"): longer

# --- 6c  "wiener": Wiener filter ---------------------------------------------------
WIENER_DB = 40.0           # static is turned down by at most this much
WIENER_OVER = 1.7          # counts as this many times louder than it is. Static
#                            comes through: 2.5. Faint crackle is missing: 1.2
WIENER_MEMORY = 0.97       # how much the piece before counts. Chirping static:
#                            0.98. Crackle sounds dull: 0.9
WIENER_WINDOW_MS = 12.8    # length of the pieces of sound it looks at

# ======================================================================
#  7  REPLAY OF RECORDINGS
# ======================================================================
REPLAY_PACKET_MS = 10.0    # a recording is fed in in pieces of this length
REPLAY_LOUD = 0.03         # the sound of a recording that is louder than this (needle
#                            board: 0.02 to 0.04, 1 = full) is turned down to it, so that
#                            the gain slider means about the same for every recording

# ======================================================================
#  8  LABELS: which tissue is the needle really in?
# ======================================================================
# While "Label" is on, hold a number key as long as the needle is in that tissue. The
# labels never change what the methods do. They only show which method is right.
LABEL_LATE_MS = 150.0      # people press and release this much too late; the labels are
#                            moved back by it. They begin before the signal does: lower
#                            (0). They begin after it: higher (250)
LABEL_LEAST_MS = 100.0     # a key that was down for a shorter time was touched by accident
LABEL_GAP_MS = 500.0       # a break between two labels up to this long is the moment in which
#                            you changed the key. A longer one = the needle was in the air
LABEL_EDGE_MS = 100.0      # moments this close to the beginning or the end of a label do not
#                            count. You press roughly: 200
LABEL_NEAR_MS = 300.0      # a border counts as found if the method saw one this close to
#                            yours

# --- improve.py: looks for settings that agree better with your labels ---------
# It changes nothing by itself, it only says what it has found.
IMPROVE_TRIES = 80         # so many combinations of settings are tried. Twice as many take
#                            twice as long, and one of them looks good by luck more easily
IMPROVE_AT_ONCE = 4        # so many recordings are computed at the same time. The computer
#                            is too slow for other work meanwhile: 2
IMPROVE_ENOUGH = 10        # with fewer labeled recordings, no result is trusted
IMPROVE_LEAST = 0.01       # ... and neither is a gain that is smaller than this (0.01 = 1 %
#                            of the labeled time) ...
IMPROVE_LUCK = 0.05        # ... or one that pure luck would give more often than this (0.05 =
#                            in 5 % of the cases)
IMPROVE_SETTINGS = {       # what may be changed, and from where to where
    "vact": {
        "VACT_SCALE": (0.5, 1.6), "VACT_LIMIT": (0.7, 3.0), "VACT_VOTES": (10.0, 60.0),
        "VACT_SMOOTH_MS": (200.0, 700.0), "VACT_SETTLE_MS": (300.0, 450.0),
        "VACT_MIN_LAYER_MS": (300.0, 1200.0), "VACT_POP": (1.0, 6.0),
        "VACT_NEW": (0.3, 6.0), "VACT_AGAIN": (3.0, 60.0), "VACT_LOOK_NEW": (0.3, 8.0),
        "VACT_ORDER": (0.05, 8.0)},
    "va": {
        "TISSUE_NEW": (0.1, 0.8), "TISSUE_NEW_LAYER_PROOF": (1.5, 5.0),
        "TISSUE_CHANGE_INSIDE": (0.5, 1.5), "TISSUE_MIN_LAYER_MS": (150.0, 500.0),
        "TISSUE_VARIATION": (2.2, 4.0), "TISSUE_DIFFERENCE": (3.2, 5.5),
        "TISSUE_EVIDENCE": (0.1, 0.35), "TISSUE_ORDER": (1.0, 8.0),
        "TISSUE_LOUDNESS_WEIGHT": (0.15, 0.8), "TISSUE_PUSH_DB": (1.0, 3.5),
        "TISSUE_GATE_DB": (6.0, 14.0), "BREAK_JUMP_DB": (3.0, 8.0),
        "BREAK_PER_DB": (0.5, 1.5), "TISSUE_LEARN_BLOCKS": (10.0, 100.0)},
    "rocket": {
        "ROCKET_SCALE": (0.5, 1.0), "ROCKET_LIMIT": (1.2, 3.5),
        "ROCKET_VOTES": (20.0, 80.0), "ROCKET_SMOOTH_MS": (200.0, 700.0),
        "ROCKET_MIN_LAYER_MS": (200.0, 800.0), "ROCKET_POP": (1.0, 6.0),
        "ROCKET_NEW": (0.3, 3.0), "ROCKET_AGAIN": (5.0, 60.0)},
    "bayes": {
        "BAYES_CHANCE": (0.0001, 0.01), "BAYES_EVIDENCE": (0.03, 0.12),
        "BAYES_MEMORY_MS": (1500.0, 4000.0), "BAYES_MIN_LAYER_MS": (300.0, 1000.0),
        "BAYES_POP": (0.5, 3.0), "BAYES_NEW": (0.3, 3.0), "BAYES_AGAIN": (5.0, 60.0)},
}
