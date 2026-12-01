import unittest

import numpy as np

from pushup_counter.pose_templates import _complete_cycles, propose_pose_templates


def synthetic_cycles(repetitions, moving_wrists=False):
    # A stationary camera sees the chest drop and rise, at eight fps.
    levels = np.tile([0, 0, 0.3, 0.7, 1, 1, 0.7, 0.3], repetitions)
    levels = np.append(levels, [0, 0])
    landmarks = np.zeros((len(levels), 33, 5))
    landmarks[:, :, 3:5] = 1
    for joint in (0, 11, 12):
        landmarks[:, joint, 0] = 0.4
        landmarks[:, joint, 1] = 0.2 + 0.3 * levels
    for wrist in (15, 16):
        landmarks[:, wrist, 0] = 0.45
        landmarks[:, wrist, 1] = 0.65 + 0.3 * levels if moving_wrists else 0.8
    for hip in (23, 24):
        landmarks[:, hip, 0] = 0.72
        landmarks[:, hip, 1] = 0.34
    thumbnails = np.zeros((len(levels), 12, 12, 3), dtype=np.uint8)
    thumbnails[:, 2:10, 4:8, :] = (20 + 185 * levels[:, None, None, None]).astype(np.uint8)
    return landmarks, thumbnails


class PoseTemplateTests(unittest.TestCase):
    def test_supported_cycles(self):
        landmarks, thumbnails = synthetic_cycles(7)
        result = propose_pose_templates(landmarks, thumbnails, 8)
        self.assertEqual(result["count"], 7)
        self.assertEqual(len(result["bottom_times_s"]), 7)
        self.assertEqual(result["confidence"], "high")

    def test_body_bounces_with_moving_hands(self):
        landmarks, thumbnails = synthetic_cycles(7, moving_wrists=True)
        self.assertIsNone(propose_pose_templates(landmarks, thumbnails, 8))

    def test_no_visible_joints(self):
        landmarks, thumbnails = synthetic_cycles(7)
        landmarks[:, :, 3:5] = 0
        self.assertIsNone(propose_pose_templates(landmarks, thumbnails, 8))

    def test_occlusion_does_not_complete_a_cycle(self):
        score = [0, 0.5, 1] + [0.5] * 8 + [0]
        top_distance = [0, 0.5, 1] + [1.1] * 8 + [0]
        bottom_distance = [1, 0.5, 0] + [1.1] * 8 + [1]
        ends, bottoms, lost = _complete_cycles(score, top_distance, bottom_distance, 8)
        self.assertFalse(ends)
        self.assertFalse(bottoms)
        self.assertTrue(lost)

    def test_cut_boundaries_are_excluded(self):
        score = np.array([1, 0.6, 0.1, 0.4, 0.8, 1, 0.4])
        ends, _, _ = _complete_cycles(score, score, 1 - score, 8)
        self.assertFalse(ends)

    def test_return_in_a_rotated_upper_pose(self):
        score = np.array([0, 0.3, 0.8, 1, 0.7, 0.44, 0.4, 0.38])
        top_distance = np.array([0, 0.4, 0.9, 1, 0.9, 0.76, 0.68, 0.65])
        upper_pose = [True, False, False, False, False, False, True, True]
        ends, bottoms, _ = _complete_cycles(score, top_distance, 1 - score, 8, upper_pose)
        self.assertEqual(ends, [7])
        self.assertEqual(bottoms, [3])

    def test_partial_support_reports_motion_without_confirming_count(self):
        stable, images = synthetic_cycles(10)
        moving, _ = synthetic_cycles(10, moving_wrists=True)
        stable[32:] = moving[32:]
        result = propose_pose_templates(stable, images, 8, allow_partial=True)
        self.assertIsNone(result["count"])
        self.assertEqual(result["observed_cycles"], 10)
        self.assertIn("limited_hand_support", result["reasons"])
