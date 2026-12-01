import unittest

import numpy as np

from pushup_counter.border_motion import measure_border_cycles


FPS = 12


def video(durations, *, bright=False, side="bottom", hidden=None):
    rng = np.random.default_rng(42)
    background = rng.integers(122, 141, (48, 48), dtype=np.uint8)
    frames = []
    end_times = []
    def add(depth):
        f = background.copy()
        if depth:
            f[-depth:, 16:35] = 220 if bright else 30
        for _ in range({"bottom": 0, "top": 2, "left": 3, "right": 1}[side]):
            f = np.rot90(f)
        frames.append(f)
    add(15)
    for i, duration in enumerate(durations):
        for depth in np.linspace(15, 0, duration)[1:]:
            add(round(depth))
        for _ in range(18 if i == hidden else 2):
            add(0)
        for depth in np.linspace(0, 15, duration)[1:]:
            add(round(depth))
        end_times.append((len(frames)-1)/FPS)
    add(15)
    add(15)
    return np.stack(frames), end_times


class BorderMotionTests(unittest.TestCase):
    def test_polarity_side_and_variable_cadence(self):
        for bright, side in [(False, "bottom"), (True,"top"), (False,"left"), (True,"right")]:
            with self.subTest(bright=bright, side=side):
                frames, ends = video([8, 6, 12, 8], bright=bright, side=side)
                r = measure_border_cycles(frames, FPS)
                self.assertEqual(r["observed_cycles"], 4)
                self.assertEqual(r["confidence"], "high")
                self.assertEqual(r["side"], side)
                self.assertTrue(all(abs(a-b) <= .25 for a,b in zip(ends,r["end_times_s"])))
                self.assertTrue(all(type(t) is float for t in r["end_times_s"]))

    def test_hidden_interval_is_not_interpolated(self):
        frames, _ = video([7, 7, 7, 7], hidden=1)
        r = measure_border_cycles(frames,FPS)
        self.assertEqual(r["observed_cycles"], 3)
        self.assertEqual(r["confidence"], "low")
        self.assertEqual(len(r["hidden_intervals_s"]), 1)
        self.assertEqual(len(r["unbounded_crossings"]), 1)

    def test_synchronous_edge_flash_or_whole_frame_camera_motion(self):
        clip, _ = video([8, 8, 8, 8])
        rng = np.random.default_rng(4321)
        pattern = rng.integers(20,240,(48,48),dtype=np.uint8)
        pan = np.stack([np.roll(pattern, round(3*np.sin(i*.4)), 0) for i in range(len(clip))])
        flash = np.tile(pattern, (len(clip),1,1))
        flash[::3,34:,12:35] = 240
        for frames in (pan, flash, np.tile(pattern,(len(clip),1,1))):
            self.assertEqual(measure_border_cycles(frames,FPS)["observed_cycles"], 0)

    def test_truncated_first_entry_has_no_prior_exit(self):
        frames, _ = video([8, 8, 8, 8])
        r = measure_border_cycles(frames[8:], FPS)
        self.assertEqual(r["observed_cycles"],3)

    def test_long_absence_at_ends_is_flagged(self):
        frames, _ = video([8, 8, 8, 8])
        blank = np.repeat(frames[8:9], 18, axis=0)
        r = measure_border_cycles(np.concatenate([blank, frames, blank]), FPS)
        self.assertEqual(r["observed_cycles"], 4)
        self.assertEqual(r["confidence"], "low")
        self.assertEqual(r["partial_boundaries"], ["initial_entry", "trailing_exit"])
        self.assertEqual(len(r["hidden_intervals_s"]), 2)
