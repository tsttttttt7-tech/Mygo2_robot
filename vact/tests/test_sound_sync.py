"""Sound and picture must stay together, whatever the clocks do."""
import numpy as np
import pytest

import auto_volume
from audio_io import AudioPlayer
from auto_volume import AutoVolume
from config import (AUDIO_BLOCK, AUDIO_GAIN_DB, AUDIO_LOUD_DB, AUDIO_MOST_DB,
                    REPLAY_LOUD, SAMPLE_RATE, VIEW_DELAY_MS)
from replay import volume_trim
from signal_store import Playhead, SignalStore


def simulate(clock, seconds=20.0, packet_ms=5.0, latency=0.02, gap=None):
    """Sensor (with its own clock) and sound card, block by block. Returns the
    delay from sensor to speaker (s) at every block, the player and the sound."""
    store = SignalStore()
    player = AudioPlayer(store)
    player.auto, player.gain_db = False, 0.0
    out, delays, sound, sent = np.zeros(AUDIO_BLOCK, np.float32), [], [], 0
    packet = int(SAMPLE_RATE * packet_ms / 1000)
    for k in range(int(seconds * SAMPLE_RATE / AUDIO_BLOCK)):
        now = k * AUDIO_BLOCK / SAMPLE_RATE
        silent = gap and gap[0] <= now < gap[1]
        due = int(now * SAMPLE_RATE * clock) // packet
        if silent:
            sent = due
        while sent < due:
            n = np.arange(store.count, store.count + packet)
            store.write(0.3 * np.sin(2 * np.pi * 440 * n / SAMPLE_RATE))
            sent += 1
        _, start, _ = player._render(out, AUDIO_BLOCK, latency, now + latency)
        # the sample `start` is heard at now + latency
        delays.append((store.count - start) / SAMPLE_RATE + latency)
        sound.append(out.copy())
    return np.array(delays), player, np.concatenate(sound)


@pytest.mark.parametrize("clock", [1.0, 0.99, 1.008, 1.04])
def test_delay_stays_constant(clock):
    delays, player, _ = simulate(clock)
    late = delays[len(delays) // 3:]
    assert player.resyncs == 0
    assert np.abs(late - VIEW_DELAY_MS / 1000.0).max() < 0.055
    assert late.std() < 0.006


def test_no_clicks():
    _, _, sound = simulate(1.008)
    steady = sound[SAMPLE_RATE:]
    # largest step of a 440 Hz tone of this level, plus a little
    assert np.abs(np.diff(steady)).max() < 0.3 * 2 * np.pi * 440 / SAMPLE_RATE * 1.1


def test_recovers_after_a_gap():
    delays, player, _ = simulate(1.0, gap=(8.0, 10.0))
    assert abs(delays[-1] - VIEW_DELAY_MS / 1000.0) < 0.02


def test_playhead_without_sound_is_smooth():
    store, clock = SignalStore(), {"t": 0.0}
    head = Playhead(store)
    seen = []
    for k in range(600):                              # 20 s at 30 pictures/s
        clock["t"] = k / 30.0
        while store.count < clock["t"] * SAMPLE_RATE:  # packets of 40 ms
            store.write(np.zeros(int(0.04 * SAMPLE_RATE)))
        seen.append(head.now(lambda: clock["t"]))
    steps = np.diff(seen[100:]) / SAMPLE_RATE * 1000.0
    assert np.all(steps > 25) and np.all(steps < 42)  # even steps of ~33 ms


def test_store_reads_what_was_written():
    store, rng = SignalStore(seconds=0.5), np.random.RandomState(0)
    everything = rng.randn(3 * SAMPLE_RATE).astype(np.float32)
    i = 0
    while i < everything.size:
        n = rng.randint(1, 3000)
        store.write(everything[i:i + n])
        i += n
    a = store.count - int(0.4 * SAMPLE_RATE)
    assert np.array_equal(store.read(a, store.count), everything[a:])
    assert np.all(store.read(0, 100) == 0)            # too old: silence
    assert np.all(store.read(store.count, store.count + 9) == 0)


def test_only_the_chosen_source_may_write():
    store = SignalStore()
    store.source = "replay"
    assert store.write(np.ones(10), "usb") is None
    assert store.write(np.ones(10), "replay") == 0
    assert store.count == 10 and store.writer == "replay"


# --- the volume sets itself -------------------------------------------------------
def played(pieces, seed=0):
    """Sound of (seconds, loudness in dB) pieces, played with the automatic volume.
    Returns the loudness (dB) that leaves the speaker in each piece and the volume
    at its end. The first 40 % of a piece are left out (time to adapt)."""
    rng = np.random.RandomState(seed)
    x = np.concatenate([10 ** (level / 20) * rng.randn(int(sec * SAMPLE_RATE))
                        for sec, level in pieces])
    store, volume = SignalStore(), AutoVolume(SAMPLE_RATE)
    late = int(SAMPLE_RATE * VIEW_DELAY_MS / 1000)
    out, before = np.zeros(x.size + late), AUDIO_GAIN_DB
    gains = np.zeros(x.size + late)
    for i in range(0, x.size - AUDIO_BLOCK, AUDIO_BLOCK):
        store.write(x[i:i + AUDIO_BLOCK].astype(np.float32))
        now = volume.follow(store, AUDIO_BLOCK / SAMPLE_RATE)
        a = i - late                                 # these samples are heard now
        if a >= 0:
            g = np.linspace(before, now, AUDIO_BLOCK)
            out[a:a + AUDIO_BLOCK] = np.tanh(x[a:a + AUDIO_BLOCK] * 10 ** (g / 20))
            gains[a:a + AUDIO_BLOCK] = g
        before = now
    levels, volumes, end = [], [], 0
    for sec, _ in pieces:
        first, end = end + int(0.4 * sec * SAMPLE_RATE), end + int(sec * SAMPLE_RATE)
        last = min(end, x.size - 2 * late)
        levels.append(10 * np.log10(np.mean(out[first:last] ** 2) + 1e-12))
        volumes.append(gains[last - 1])
    return np.array(levels), np.array(volumes)


@pytest.mark.parametrize("tissue", [-65.0, -50.0, -30.0])
def test_faint_and_loud_tissue_are_heard_equally_well(tissue):
    levels, _ = played([(2, -100), (6, tissue)])
    assert abs(levels[1] - AUDIO_LOUD_DB) < 2.5


def test_static_is_not_turned_up_in_the_air():
    _, volumes = played([(3, -80), (6, -50), (20, -80)])
    assert abs(volumes[2] - volumes[1]) < 1.0


def test_volume_goes_down_before_a_loud_moment():
    """The very first piece of a sudden loud sound is not too loud, either."""
    levels, _ = played([(2, -100), (6, -60), (0.02, -15), (1, -60)])
    assert levels[2] < AUDIO_MOST_DB + 3.0


def test_gain_slider_and_auto():
    """By hand the gain stays where it is. With "Auto" it goes on from there and moves
    by itself, and when "Auto" is switched off again, it stays where it has arrived."""
    store, out = SignalStore(), np.zeros(AUDIO_BLOCK, np.float32)
    player, rng = AudioPlayer(store), np.random.RandomState(0)

    def play(seconds, level):
        for _ in range(int(seconds * SAMPLE_RATE / AUDIO_BLOCK)):
            store.write((level * rng.randn(AUDIO_BLOCK)).astype(np.float32))
            player._render(out, AUDIO_BLOCK, 0.0, 0.0)

    assert not player.auto and player.gain_db == AUDIO_GAIN_DB
    player.gain_db = 12.0
    play(2.0, 0.00001)                                   # the background, then a tissue
    play(2.0, 0.0005)
    assert player.gain_db == 12.0
    assert out.std() == pytest.approx(0.0005 * 10 ** (12 / 20), rel=0.2)
    player.auto = True
    play(0.02, 0.0005)
    assert abs(player.gain_db - 12.0) < 1.0
    play(6.0, 0.0005)
    arrived = player.gain_db
    assert arrived > 35.0                                # faint: turned up
    player.auto = False
    play(1.0, 0.1)
    assert player.gain_db == arrived


def test_loud_recordings_are_turned_down():
    """... but not on the slider, and faint ones stay as they are."""
    x = np.random.RandomState(0).randn(SAMPLE_RATE)
    assert volume_trim(0.0001 * x) == 0.0 and volume_trim(0.0 * x) == 0.0
    trim = volume_trim(0.3 * x)
    loud = np.percentile(np.abs(0.3 * x), 99.9) * 10 ** (trim / 20)
    assert loud == pytest.approx(REPLAY_LOUD, rel=0.05)
    player = AudioPlayer(SignalStore())
    player.another_source(trim)
    assert player.gain_db == AUDIO_GAIN_DB and player.trim_db == trim


def test_fixed_volume(monkeypatch):
    monkeypatch.setattr(auto_volume, "AUDIO_GAIN_LIMITS_DB", (30.0, 30.0))
    _, volumes = played([(2, -100), (3, -60), (3, -30)])
    assert np.allclose(volumes, 30.0)
