"""The USB needle: nothing may be lost, shifted or invented on the way in."""
import os
import sys
import time

import numpy as np
import pytest

from fake_board import CAL, FS, N, READY, FakeBoard, frame, to_codes

from config import SAMPLE_RATE, USB_DECIMATE, USB_FULL_SCALE_MV
from signal_store import SignalStore
from usb_needle import FrameParser, NeedleInput, NeedleUsb


def ramp(n_frames):
    return (np.arange(n_frames * N) * 7 % 4096).astype(np.uint16)


def test_parser_any_packet_size():
    codes = ramp(40)
    data = b"\r\nneedle_usb v6 starting\r\n"
    for k in range(40):
        if k % 15 == 3:
            data += READY
        data += frame(k, codes[k * N:(k + 1) * N], button=k == 7)
    rng = np.random.RandomState(1)
    for largest in (1, 3, 50, 700, 5000):
        parser, got, i = FrameParser(), [], 0
        while i < len(data):
            n = rng.randint(1, largest + 1)
            got += parser.feed(data[i:i + n])
            i += n
        assert [f[0] for f in got] == list(range(40))
        assert np.array_equal(np.concatenate([f[4] for f in got]), codes)
        assert [f[0] for f in got if f[2]] == [7]
        assert parser.lines[0] == "needle_usb v6 starting"
        assert sum("cal=" in line for line in parser.lines) == 3


def test_parser_survives_lost_bytes():
    codes = ramp(30)
    data = b"".join(frame(k, codes[k * N:(k + 1) * N]) for k in range(30))
    broken = data[100:5000] + data[5333:9000] + data[9001:]      # three holes
    parser, got = FrameParser(), []
    for i in range(0, len(broken), 64):
        got += parser.feed(broken[i:i + 64])
    assert len(got) >= 26
    for seq, _, _, _, c in got:                     # what is left is correct
        assert np.array_equal(c, codes[seq * N:(seq + 1) * N])


def run_input(codes, group=3, drop=(), needle=None):
    needle = needle or NeedleInput()
    needle.set_calibration(READY.decode())
    out, raw, marks = [], [], []
    frames = [(k, FS, False, 0, codes[k * N:(k + 1) * N])
              for k in range(codes.size // N) if k not in drop]
    for i in range(0, len(frames), group):
        new = needle.process(frames[i:i + group])
        assert new.cut.size == new.slow.size == new.signal.size
        out.append(new.signal)
        raw.append(new.raw)
    return np.concatenate(out), np.concatenate(raw), needle


def tone(freq, mv, seconds=3.0):
    return mv * np.sin(2 * np.pi * freq * np.arange(int(seconds * FS)) / FS)


def level(x, freq, rate=SAMPLE_RATE):
    """Amplitude of one tone in the last second of x."""
    x = x[-rate:]
    return 2 * abs(np.mean(x * np.exp(-2j * np.pi * freq * np.arange(x.size) / rate)))


@pytest.mark.parametrize("freq", [130, 440, 1030, 5030, 12030])
def test_tones_keep_their_level(freq):
    out, _, _ = run_input(to_codes(tone(freq, 300.0)))
    assert level(out, freq) == pytest.approx(300.0 / USB_FULL_SCALE_MV, rel=0.05)


def test_offset_and_ultrasound_are_removed():
    out, _, _ = run_input(to_codes(tone(33000, 300.0), bias_mv=1200.0))
    assert abs(out[-SAMPLE_RATE:].mean()) < 1e-4
    # 33 kHz must not come back as a 7 kHz whistle
    assert level(out, abs(SAMPLE_RATE - 33000)) < 0.002 * 300 / USB_FULL_SCALE_MV


@pytest.mark.parametrize("mains", [50.0, 49.6, 50.3])
def test_hum_is_removed_but_not_the_rest(mains):
    """49.6: what 50 Hz looks like if the board samples 0.8 % too fast."""
    sound = tone(1030, 100.0)
    sound[:int(1.5 * FS)] = 0.0                       # the needle starts in the air
    mv = (tone(mains, 60.0) + tone(3 * mains, 30.0) + tone(9 * mains, 10.0)
          + sound)
    out, _, _ = run_input(to_codes(mv))
    for k, size in ((1, 60.0), (3, 30.0), (9, 10.0)):
        assert level(out, k * mains) < 0.05 * size / USB_FULL_SCALE_MV
    assert level(out, 1030) == pytest.approx(100 / USB_FULL_SCALE_MV, rel=0.05)


def test_no_ringing_after_loud_contact():
    """Loud sound stops: silence right afterwards, no after-ring. (A pure tone
    within about 5 Hz of 50, 100, 150 ... Hz is taken for hum; this one is not.)"""
    t = np.arange(4 * FS) / FS
    loud = 400.0 * np.sin(2 * np.pi * 430 * t) * ((t > 1.5) & (t < 2.7))
    rng = np.random.RandomState(0)
    loud += 200.0 * rng.randn(t.size) * ((t > 1.5) & (t < 2.7))
    x = tone(49.6, 60.0, 4.0) + tone(148.8, 30.0, 4.0) + loud
    out, _, needle = run_input(to_codes(x))
    end = out.size - int((4.0 - 2.7) * SAMPLE_RATE)        # contact ends here
    after = out[end + 800:end + 8000]                      # 20 .. 200 ms later
    before = out[end - 20000:end]
    assert level(out[:end], 430) == pytest.approx(400 / USB_FULL_SCALE_MV, rel=0.05)
    assert after.std() < 0.01 * before.std()               # -40 dB


def test_hum_that_jumps_when_touching():
    t = np.arange(4 * FS) / FS
    x = (tone(49.7, 20.0, 4.0) + tone(3 * 49.7, 10.0, 4.0)) * np.where(t > 2, 5, 1)
    out, _, _ = run_input(to_codes(x))
    late = out[out.size - int(1.5 * SAMPLE_RATE):]         # from 0.5 s after it
    assert late.std() < 0.05 * 100.0 / np.sqrt(2) / USB_FULL_SCALE_MV


def test_hum_and_hand_force_while_the_needle_touches():
    """Contact changes the hum, the tissue crackles, and the hand pushes slowly
    but far harder than the crackle: only the crackle may be left."""
    t = np.arange(5 * FS) / FS
    touch = (t > 2) & (t < 4)
    rng = np.random.RandomState(3)
    hum = sum(a * np.sin(2 * np.pi * k * 49.6 * t + k) for k, a in
              ((1, 30.0), (3, 6.0), (5, 3.0), (7, 2.0)))
    hum = hum * np.where(touch, 2.5, 1.0)
    force = np.where(touch, 400.0 * np.sin(2 * np.pi * 0.4 * (t - 2)), 0.0)
    crackle = np.zeros(t.size)
    for at in np.arange(2.2, 3.9, 0.1):
        i = int(at * FS)
        crackle[i:i + 400] += 15.0 * rng.randn(400)
    out, _, _ = run_input(to_codes(hum + force + crackle, bias_mv=1200.0))
    only, _, _ = run_input(to_codes(crackle, bias_mv=1200.0))
    a, b = (out.size - int((5 - s) * SAMPLE_RATE) for s in (2.6, 3.9))
    left = out - only                                  # in millivolts:
    assert left[a:b].std() < 0.5 / USB_FULL_SCALE_MV   # 1/100 of the hum
    assert left[-SAMPLE_RATE // 2:].std() < 0.5 / USB_FULL_SCALE_MV


def test_saturated_moments_are_marked():
    """Where the converter is at its limit, and only there."""
    mv = tone(700, 100.0)
    i = int(2.0 * FS)
    mv[i:i + 4000] = 5000.0                            # far beyond the converter
    codes = to_codes(mv)
    needle, cuts = NeedleInput(), []
    needle.set_calibration(READY.decode())
    for k in range(codes.size // N):
        frame_k = (k, FS, False, 0, codes[k * N:(k + 1) * N])
        cuts.append(needle.process([frame_k]).cut)
    cut = np.concatenate(cuts)
    end = cut.size - (codes.size - i - 4000 - needle.lag) // USB_DECIMATE
    assert cut.sum() == 2000 and cut[end - 2000:end].all()


def test_result_does_not_depend_on_packets():
    codes = to_codes(tone(700, 200.0) + tone(9000, 80.0))
    a, ra, _ = run_input(codes, group=1)
    b, rb, _ = run_input(codes, group=7)
    n = min(a.size, b.size)
    # the settling time at the start is dropped in whole packets
    assert np.allclose(a[-n:], b[-n:], atol=1e-6)
    assert np.array_equal(ra[-n * USB_DECIMATE:], rb[-n * USB_DECIMATE:])


def test_lost_frames_keep_the_time():
    codes = to_codes(tone(700, 200.0))
    full, _, _ = run_input(codes, group=1)
    holes, raw, needle = run_input(codes, group=1, drop={300, 301, 420})
    assert needle.lost == 3
    assert holes.size == full.size and raw.size == full.size * USB_DECIMATE
    assert np.allclose(holes[-2000:], full[-2000:], atol=2e-3)   # still in phase


@pytest.mark.skipif(sys.platform == "win32", reason="no virtual serial port")
@pytest.mark.parametrize("clock", [1.0, 1.008])
def test_whole_way_through_a_serial_port(clock):
    """Pretend board -> serial port -> thread -> store, in real time."""
    mv = tone(1030, 200.0, seconds=6.0)       # not a multiple of 50 Hz (hum)
    board = FakeBoard(to_codes(mv), clock=clock, buttons=(3.0,)).start()
    store = SignalStore()
    needle = NeedleUsb(store)
    said = []
    needle.on_status = lambda kind, text: said.append((kind, text))
    try:
        needle.start(board.port)
        assert board.done.wait(12.0)
        time.sleep(0.2)
        assert needle.input.calibration is not None
        assert list(needle.input.calibration) == CAL
        assert needle.input.lost == 0
        expected = board.sent * N // USB_DECIMATE
        assert expected - 0.6 * SAMPLE_RATE < store.count <= expected
        early = level(store.read(SAMPLE_RATE, 2 * SAMPLE_RATE), 1030)
        assert early == pytest.approx(200 / USB_FULL_SCALE_MV, rel=0.05)
        # a tone that never changes comes from a machine: it is being removed
        late = store.read(store.count - SAMPLE_RATE, store.count)
        assert level(late, 1030) < 0.5 * early
        assert any(kind == "streaming" for kind, _ in said)
        # the BOOT press at 3.0 s lands at the right sample (within one frame)
        lead = expected - store.count              # dropped while settling
        marks = store.marks(0, store.count)
        assert len(marks) == 1
        assert abs(marks[0] + lead - 3.0 * SAMPLE_RATE) <= N
    finally:
        needle.stop()
        board.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="no virtual serial port")
def test_cable_pulled_out_and_plugged_in_again(tmp_path):
    port, said = str(tmp_path / "port"), []
    codes = to_codes(tone(1030, 200.0))
    store = SignalStore()
    needle = NeedleUsb(store)
    needle.on_status = lambda kind, text: said.append((kind, text))

    def wait(until):
        for _ in range(400):
            if until():
                return True
            time.sleep(0.01)
        return False

    def says(kind, word):
        return said and said[-1][0] == kind and word in said[-1][1]

    try:
        for _ in range(2):
            board = FakeBoard(codes, loop=True).start()
            os.symlink(board.port, port)
            if not needle.running:
                needle.start(port)
            before = store.count
            assert wait(lambda: says("streaming", "80 kHz"))
            assert wait(lambda: store.count > before)      # new samples arrive
            os.remove(port)
            board.stop()
            assert wait(lambda: says("busy", "Waiting for the USB cable"))
        assert any("unplugged" in text for _, text in said)
        assert not any("USB problem" in text for _, text in said)
    finally:
        needle.stop()
