import unittest

from pushup_counter.count_pushups import ArmPose, ArmTrack


def track(angles):
    arm = ArmTrack()
    for i, angle in enumerate(angles):
        pose = None if angle is None else ArmPose(angle, 0.9 if angle >= 145 else 0.6)
        arm.update(i / 8, pose)
    return arm.reps


class CycleTests(unittest.TestCase):
    def test_two_cycles_and_top_hold(self):
        self.assertEqual(track([160, 130, 90, 120, 157, 165, 121, 93, 125, 160]), [0.5, 1.125])

    def test_incomplete_edges(self):
        self.assertEqual(track([88, 125, 161, 133, 87]), [])

    def test_partial_dip(self):
        self.assertEqual(track([160, 139, 128, 135, 160]), [])

    def test_tracking_gap(self):
        self.assertEqual(track([160, 132, 90] + [None] * 5 + [158]), [])

    def test_one_frame_jitter(self):
        self.assertEqual(track([160, 90, 160]), [])

    def test_bending_an_arm_in_place(self):
        arm = ArmTrack()
        for i, angle in enumerate([160, 130, 90, 90, 120, 157]):
            arm.update(i / 8, ArmPose(angle, 0.9))
        self.assertEqual(arm.reps, [])
