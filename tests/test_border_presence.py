import unittest

import numpy as np

from pushup_counter.border_presence import FPS, _cycles, track_border_presence


def scene(cycles=5, *, extended_loss=False):
    rng = np.random.default_rng(16)
    background = rng.integers(140, 200, (80, 80, 3), dtype=np.uint8)
    frames = []
    for i in range(cycles * FPS + 1):
        depth = round(30 * max(0, np.cos(2 * np.pi * i / FPS)))
        frame = background.copy()
        if depth:
            frame[-depth:, 22:56] = [35, 50, 62]
        frames.append(frame)
        if extended_loss and i == (2 * FPS + FPS // 2):
            frames.extend([background] * (2 * FPS))
    return np.stack(frames)


class BorderPresenceTests(unittest.TestCase):
    def test_complete_real_pixel_excursions_in_any_direction(self):
        frames = scene()
        for edge in ("bottom", "right", "top", "left"):
            with self.subTest(edge=edge):
                result = track_border_presence(frames)
                self.assertEqual(result["edge"], edge)
                self.assertEqual(result["observed_cycles"], 5)
                np.testing.assert_allclose(
                    result["end_times_s"], np.arange(1, 6), atol=0.09
                )
                self.assertIn(
                    "silhouette_does_not_identify_exercise", result["limitations"]
                )
                self.assertNotIn("count", result)
            frames = np.rot90(frames, axes=(1, 2)).copy()

    def test_lost_interval_does_not_extrapolate_cycles(self):
        result = track_border_presence(scene(6, extended_loss=True))
        self.assertEqual(result["observed_cycles"], 6)
        self.assertTrue(
            any(
                start < 2.5 and end > 4.5
                for start, end in result["extended_absence_intervals_s"]
            )
        )

    def test_clip_ending_mid_ascent_does_not_acquire_an_extra_complete_cycle(self):
        # The final frame crosses the coarse foreground threshold but lies well
        # below the characteristic high occupancy the preceding full cycles reach.
        trace = np.tile(
            [
                0.22,
                0.21,
                0.17,
                0.11,
                0.05,
                0.01,
                0,
                0,
                0,
                0,
                0,
                0.01,
                0.05,
                0.11,
                0.17,
                0.21,
            ],
            4,
        )
        partial = np.r_[trace[:49], trace[49:61], 0.12, 0.14, 0.14]
        fit = _cycles(partial, 16)
        self.assertEqual(len(fit["events"]), 3)
        # A visible fragment of the first descent cannot supply its missing top.
        starting_low = np.r_[0.14, 0.13, 0.12, 0.09, 0.04, 0.01, 0, 0, trace, 0.22]
        fit = _cycles(starting_low, 16)
        self.assertEqual(len(fit["events"]), 4)
        self.assertGreaterEqual(fit["events"][0]["start_s"], .5)

    def test_final_approach_to_camera_after_return_does_not_move_end_time(self):
        base = [
            0.22,
            0.19,
            0.15,
            0.1,
            0.05,
            0.01,
            0,
            0,
            0,
            0,
            0,
            0.01,
            0.05,
            0.11,
            0.17,
            0.21,
        ]
        approach = [
            0.23,
            0.20,
            0.14,
            0.08,
            0.04,
            0.01,
            0,
            0,
            0,
            0,
            0.02,
            0.08,
            0.15,
            0.21,
            0.23,
            0.22,
            0.21,
            0.21,
            0.23,
            0.24,
            0.31,
            0.40,
            0.48,
        ]
        fit = _cycles(np.r_[base * 4, approach], 16)
        self.assertEqual(len(fit["events"]), 5)
        self.assertAlmostEqual(fit["events"][-1]["end_s"], (64 + 13) / 16, delta=0.13)

    def test_interior_motion_and_blank_scene_abstain(self):
        frames = scene()
        central = np.broadcast_to(
            np.array([145, 155, 165], np.uint8), (len(frames), 90, 90, 3)
        ).copy()
        central[:, 20:70, 20:70] = frames[:, 30:80, 15:65]
        self.assertIsNone(track_border_presence(central)["observed_cycles"])
        self.assertIsNone(
            track_border_presence(np.zeros_like(frames))["observed_cycles"]
        )

    def test_invalid_fps_and_array(self):
        with self.assertRaises(ValueError):
            track_border_presence(scene(), 0)
        with self.assertRaises(ValueError):
            track_border_presence(np.ones((3, 4, 5)))
