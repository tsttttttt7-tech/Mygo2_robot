"""Sound and picture must stay together, whatever the clocks do."""
import numpy as np
import pytest

from audio_io import AudioPlayer
from config import AUDIO_BLOCK, SAMPLE_RATE, VIEW_DELAY_MS
from signal_store import Playhead, SignalStore


def simulate(clock, seconds=20.0, packet_ms=5.0, latency=0.02, gap=None):
    """Sensor (with its own clock) and sound card, block by block. Returns the
    delay from sensor to speaker (s) at every block, the player and the sound."""
    store = SignalStore()
    player = AudioPlayer(store)
    player.gain_db = 0.0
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
