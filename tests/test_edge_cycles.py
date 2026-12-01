import unittest

import numpy as np

from pushup_counter.edge_cycles import bridge_edge_cycles


FPS = 12


def closeup(width, down_frames=8, invisible_frames=2, return_frames=8):
    # The moving boundary leaves the frame at the bottom, briefly exposing
    # only a still backdrop. Vary width, tempo and exposure independently.
    frame = np.full((36, 36), 190, np.uint8)
    positions = [*np.linspace(11, 36, down_frames, endpoint=False),
                 *([36] * invisible_frames), *np.linspace(36, 11, return_frames)]
    left = (36 - width) // 2
    frames = []
    for pos in positions:
        image = frame.copy()
        image[round(pos):, left:left+width] = 32
        frames.append(image)
    return np.array(frames)


def embed(shot, *, lower_on_return=False):
    upper = np.full((36, 36), 58, np.uint8)
    upper[7:18, 8:28] = 94
    lower = np.full_like(upper, 58)
    lower[18:29, 8:28] = 94
    lead = [upper, upper, lower, upper] * 2 + [upper] * 5
    end = len(lead) + len(shot)
    recording = np.stack(lead + list(shot) + [lower if lower_on_return else upper] * 6)
    anchors = [{"start_s": a/FPS, "bottom_s": (a+2)/FPS, "end_s": (a+3)/FPS} for a in (0, 4)]
    return recording, anchors, end


class CloseupTests(unittest.TestCase):
    def test_isolated_observed_cycle_at_different_scales_and_tempos(self):
        for width, duration in [(10, 7), (22, 10), (28, 12)]:
            with self.subTest(width=width, duration=duration):
                recorded, anchors, end = embed(closeup(width, duration, 1, duration))
                recovered = bridge_edge_cycles(recorded, anchors, FPS)
                self.assertEqual(len(recovered), 1)
                self.assertAlmostEqual(recovered[0]["end_s"], end/FPS, places=3)

    def test_long_invisible_interval_and_already_counted(self):
        images, anchors, _ = embed(closeup(16, invisible_frames=15))
        self.assertEqual(bridge_edge_cycles(images, anchors, FPS), [])
        images, anchors, _ = embed(closeup(16))
        observed = bridge_edge_cycles(images, anchors, FPS)
        self.assertEqual(len(observed), 1)
        self.assertEqual(bridge_edge_cycles(images, anchors + observed, FPS), [])

    def test_overlay_motion_without_matching_posture(self):
        images, anchors, _ = embed(closeup(18), lower_on_return=True)
        self.assertEqual(bridge_edge_cycles(images, anchors, FPS), [])

    def test_static_flash_and_two_excursions(self):
        one = closeup(18)
        flashing = np.tile(one[0], (len(one), 1, 1))
        flashing[6:13, 14:, 9:27] = 190
        for clip in [np.tile(one[0], (len(one), 1, 1)), flashing, np.concatenate([one, one])]:
            with self.subTest(length=len(clip)):
                images, anchors, _ = embed(clip)
                self.assertEqual(bridge_edge_cycles(images, anchors, FPS), [])
