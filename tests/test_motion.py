from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from pushup_counter.motion import FPS, GRID, _alternating_region, motion_from_frames, propose_motion


class MotionTests(unittest.TestCase):
    def test_patch_alternates_only_in_one_phase(self):
        events = [
            {"start_s": i * 2, "bottom_s": i * 2 + .75, "end_s": i * 2 + 1.5}
            for i in range(12)
        ]
        tests = [
            (["bottom_s"], range(0, 12, 2), "bottom"),
            (["end_s"], range(1, 12, 2), "top"),
            (["bottom_s"], range(12), None),  # same raised limb every time
            (["bottom_s"], [3], None),  # a single change of posture
            (["bottom_s"], [0, 2, 4], None),  # alternation only in first half
            (["start_s", "bottom_s"], range(0, 12, 2), None),
        ]
        for keys, active, expected in tests:
            with self.subTest(keys=keys, active=active):
                images = np.full((24 * FPS, GRID, GRID), 60, np.uint8)
                for i in active:
                    for key in keys:
                        frame = round(events[i][key] * FPS)
                        images[max(0, frame - 1):frame + 2, 17:23, 8:14] = 170
                region = _alternating_region(images, events)
                if expected is None:
                    self.assertIsNone(region)
                else:
                    self.assertEqual(region["phase"], expected)
                    self.assertEqual(region["event_key"], keys[0])
                    self.assertAlmostEqual(region["x"], 10.5 / (GRID - 1), places=2)
                    self.assertAlmostEqual(region["y"], 19.5 / (GRID - 1), places=2)
                    self.assertGreater(region["area_fraction"], .012)
                    self.assertIsNone(_alternating_region(images, events[:7]))

    def test_stationary_clip(self):
        images = np.zeros((24, GRID, GRID), np.uint8)
        vertical = np.zeros((23, GRID, GRID), np.float32)
        result = motion_from_frames(images, vertical)
        self.assertIsNone(result["count"])
        self.assertEqual(result["confidence"], "low")

    def test_uniform_camera_motion(self):
        times = np.arange(60) / FPS
        rng = np.random.default_rng(42)
        scene = rng.integers(30, 200, (GRID, GRID), dtype=np.uint8)
        offsets = np.rint(3 * np.sin(2 * np.pi * times)).astype(int)
        images = np.stack([np.roll(scene, int(offset), axis=0) for offset in offsets])
        vertical = np.broadcast_to(np.diff(offsets)[:, None, None], (len(times)-1, GRID, GRID))
        self.assertIsNone(motion_from_frames(images, vertical)["count"])

    def test_five_cycles_plus_unfinished_descent(self):
        rng = np.random.default_rng(6)
        background = rng.integers(20, 80, (144, 144), dtype=np.uint8)
        subject = rng.integers(110, 230, (52, 65), dtype=np.uint8)
        for dark in (False, True):
            with self.subTest(dark=dark), tempfile.TemporaryDirectory() as work:
                path = Path(work) / "five.avi"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (144, 144))
                try:
                    for tick in range(5 * FPS + FPS // 2 + 1):
                        y = round(27 + 17 * (1 - np.cos(2 * np.pi * tick / FPS)))
                        frame = background.copy()
                        frame[y:y+52, 39:104] = subject
                        if dark:
                            frame //= 8
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
                finally:
                    writer.release()
                result = propose_motion(path)
                self.assertEqual(result["count"], 5)
                self.assertNotIn("alternating_region", result)
                self.assertEqual(result["low_light_equalization"], dark)
                self.assertEqual(len(result["end_times_s"]), 5)
                self.assertTrue(all(abs(t - i) < .25 for i, t in enumerate(result["end_times_s"], start=1)))
