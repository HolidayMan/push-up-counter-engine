import unittest

from pushup_counter.sampling import sampling_plan


def motion(periods, **fields):
    timestamps = [1.0]
    for period in periods:
        timestamps.append(timestamps[-1] + period)
    return {"confidence": "high", "end_times_s": timestamps, "reasons": [], **fields}


def profile(variant="standard", tempo="moderate", confidence="high"):
    return {"exercise_variant": variant, "variant_confidence": confidence, "tempo": tempo}


class AdaptiveSamplingTests(unittest.TestCase):
    def test_slow_compound_set_preserves_phase_detail(self):
        slow = motion([2] * 8)
        basic = sampling_plan(profile(tempo="slow"), slow)
        turns = sampling_plan(profile("rotation", "slow"), slow)
        self.assertEqual((basic["fps"], turns["fps"]), (4, 6))
        self.assertIn("before the turn", turns["instructions"])

    def test_fast_burst_embedded_in_slow_set(self):
        result = sampling_plan(profile("mixed", "slow"), motion([2] * 20 + [.6, .6] + [2] * 20))
        self.assertEqual(result["fast_period_s"], .6)
        self.assertEqual(result["fps"], 12)

    def test_uncertain_peaks_and_pause_do_not_create_fast_burst(self):
        m = motion([2, 2, 2, .4, .4, 14, 2, 2, 2])
        m["uncertain_end_times_s"] = m["end_times_s"][4:6]
        self.assertEqual(sampling_plan(profile(), m)["fast_period_s"], 2)

    def test_unreliable_motion_falls_back_to_visual_tempo(self):
        for m in (motion([1, 1, 1], confidence="low"), motion([1, 1, 1], reasons=["spatial_masks_disagree"]),
                  motion([1, 1]), motion([1, float("nan"), 1]), motion([1, -1, 1])):
            with self.subTest(m=m):
                out = sampling_plan(profile(tempo="fast"), m)
                self.assertEqual((out["fps"], out["fast_period_s"]), (10, None))

    def test_low_variant_confidence_and_prompt_isolation(self):
        p = {**profile("rotation", "unknown", "low"), "count": 987, "observations": ["private evidence"]}
        m = motion([.75] * 7)
        pl = sampling_plan(p, m)
        self.assertEqual(pl["exercise_variant"], "unclear")
        self.assertNotIn("987", pl["instructions"])
        self.assertNotIn("private evidence", pl["instructions"])
        self.assertEqual(pl["instructions"], sampling_plan({}, {})["instructions"])


class ProfileTests(unittest.TestCase):
    def test_a_visible_knee_drive_changes_the_phase_plan(self):
        from pushup_counter.sampling import exercise_profile
        overview = {"exercise_variant": "standard", "variant_confidence": "high", "tempo": "slow"}
        details = {"exercise_variant": "spiderman", "variant_confidence": "high",
                   "variant_evidence": "Knee moves toward the same side elbow at the bottom."}
        profile = exercise_profile(overview, overview, details)
        self.assertEqual(profile["exercise_variant"], "spiderman")
        self.assertEqual(profile["variant_source"], "form")
        self.assertGreater(sampling_plan(profile, {})["fps"], sampling_plan(overview, {})["fps"])

    def test_unreconciled_conflict_abstains_on_type(self):
        from pushup_counter.sampling import exercise_profile
        types = [{"exercise_variant": v, "variant_confidence": "high"} for v in ("incline", "decline")]
        self.assertEqual(exercise_profile(*types)["exercise_variant"], "unclear")

    def test_weak_knee_drive_needs_additional_visual_evidence(self):
        from pushup_counter.sampling import exercise_profile
        detail = profile("spiderman", confidence="medium")
        self.assertEqual(exercise_profile({}, form=detail)["exercise_variant"], "unclear")
        motion_map = {"alternating_region": {"phase": "bottom", "x": .2, "y": .7}}
        self.assertEqual(exercise_profile({}, form=detail, motion=motion_map)["exercise_variant"], "spiderman")
        self.assertEqual(sampling_plan(profile("spiderman"), {})["instructions"],
                         sampling_plan(profile("standard"), {})["instructions"])
