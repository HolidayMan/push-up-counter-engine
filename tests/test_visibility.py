import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pushup_counter.motion import FPS, GRID, _visibility_probe
from pushup_counter.count_pushups import _interior_tracking_gaps
from pushup_counter.timeline_judge import Page
from pushup_counter.visibility import SIDE, _page, _read, judge_visibility, needs_visibility_review
from pushup_counter.vision_judge import VisionFailure
from pushup_counter.votes import conclusion


def context(activity="supported_exercise", coverage="continuous", gaps=None):
    return {"activity_context": activity, "coverage": coverage, "confidence": "high",
            "hidden_intervals_s": gaps or [], "explanation": "The adjacent phase shows how the torso is supported."}


def response(data):
    return {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps(data)}]}]}


def numeric(times, **extra):
    return {"end_times_s": times, "count": len(times), "confidence": "high", **extra}


def review(**args):
    return {**context(**args), "status": "classified"}


class VisibilityTests(unittest.TestCase):
    def test_tracker_requires_subject_visible_on_both_sides_of_gap(self):
        track = np.full((32, 33, 5), .7)
        track[8:24] = np.nan
        self.assertEqual(_interior_tracking_gaps(track, 8), [[1., 3.]])
        track[24:] = np.nan
        self.assertEqual(_interior_tracking_gaps(track, 8), [])

    def test_featureless_and_still_are_different_signals(self):
        textured = np.random.default_rng(42).integers(50, 180, (GRID, GRID), dtype=np.uint8)
        scene = np.repeat(textured[None, :, :], 4*FPS, axis=0)
        self.assertEqual(_visibility_probe(scene), {"stationary_textured_scene": True})
        scene[FPS:2*FPS] = 0
        facts = _visibility_probe(scene)
        self.assertEqual(facts["featureless_intervals_s"], [[1., 2.]])
        self.assertNotIn("stationary_textured_scene", facts)
        self.assertTrue(needs_visibility_review({}, {"visibility_probe": facts}, {}))

    def test_border_page_keeps_last_frame_and_time(self):
        scene = np.zeros((SIDE, SIDE, 3), dtype=np.uint8)
        frames = [scene.copy() for _ in range(10)]
        frames[3][-5:, 4:8, :] = 160
        page = _page(frames, 16)
        self.assertEqual((page.start, page.stop), (16, 26))
        self.assertTrue(page.jpeg.startswith(b"\xff\xd8"))

    def test_validates_gaps_and_no_hidden_count_fields(self):
        data = context(coverage="possible_hidden_reps", gaps=[{"start_s": 1, "stop_s": 2}])
        self.assertEqual(_read(response(data), 0, 3), data)
        for bad in (dict(data, hidden_intervals_s=[]), dict(data, count=3),
                    dict(data, hidden_intervals_s=[{"start_s":1,"stop_s":5}]),
                    dict(data, coverage="brief_phase_exits")):
            with self.assertRaises(VisionFailure):
                _read(response(bad), 0, 3)

    def test_multiple_pages_preserve_obscured_interval(self):
        def pages(_):
            yield from (Page(i*16, (i+1)*16, b"photo") for i in range(9))
        answers = iter([response(context()), response(context(coverage="possible_hidden_reps",
                                                              gaps=[{"start_s":8,"stop_s":9}]))])
        with patch("pushup_counter.visibility._pages", side_effect=pages):
            result = judge_visibility(Path("test"), transport=lambda req, t:next(answers))
        self.assertEqual(result["coverage"], "possible_hidden_reps")
        self.assertEqual(result["requests"], 2)

    def test_brief_exit_unblocks_independently_observed_motion_only(self):
        times = [1, 2, 3, 4]
        edge = numeric(times, confidence="low", counts_by_spatial_mask=[4, 4, 4],
                       reasons=["motion_concentrated_at_edge_or_small_region"])
        data = {"pose": {}, "motion": edge, "frames": numeric(times),
                "visibility": review(coverage="brief_phase_exits")}
        yes = conclusion(data)
        self.assertEqual(yes["count"], 4)
        self.assertEqual(yes["quorum"]["confirmed_by"], ["motion", "vision"])
        data["motion"] = dict(edge, counts_by_spatial_mask=[4, 4, 3])
        self.assertIsNone(conclusion(data)["count"])
        data["motion"] = edge
        data.pop("frames")
        self.assertIsNone(conclusion(data)["count"])

    def test_unknown_body_and_long_gap_override_two_local_totals_and_preserve_motion(self):
        data = {"pose": numeric([1, 2, 3]), "motion": numeric([1, 2, 3])}
        data["visibility"] = review(activity="unidentified", coverage="indeterminate")
        result = conclusion(data)
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["observed_motion_cycles"], 3)
        data["visibility"] = review(coverage="possible_hidden_reps",
                                    gaps=[{"start_s":1.5, "stop_s":2.5}])
        result = conclusion(data)
        self.assertIsNone(result["count"])
        self.assertIsNone(result["estimate"])
        self.assertEqual(result["observed_motion_cycles"], 2)
        data.pop("visibility")
        data["motion"]["visibility_probe"] = {"featureless_intervals_s": [[1.5,2.5]]}
        self.assertIsNone(conclusion(data)["count"])

    def test_motion_zero_requires_stationary_pixels_and_semantic_coverage(self):
        data = {"pose": {}, "frames": numeric([]),
                "motion": {"end_times_s": [], "visibility_probe": {"stationary_textured_scene": True}}}
        self.assertIsNone(conclusion(data)["count"])
        data["visibility"] = review(activity="other_visible_activity")
        self.assertEqual(conclusion(data)["count"], 0)
        data["visibility"] = review(activity="unidentified")
        self.assertIsNone(conclusion(data)["count"])
        data["visibility"] = review()
        data["motion"]["visibility_probe"] = {}
        self.assertIsNone(conclusion(data)["count"])

    def test_measurement_from_closeup_needs_explicit_visibility(self):
        times = [1, 2, 3]
        data = {"pose": {}, "motion": numeric(times, closeup_events=[{"start_s":1.3, "end_s":2}]),
                "frames": numeric(times)}
        self.assertIsNone(conclusion(data)["count"])
        data["visibility"] = review(coverage="brief_phase_exits")
        self.assertEqual(conclusion(data)["count"], 3)
        data["visibility"] = review(coverage="possible_hidden_reps",
                                    gaps=[{"start_s":1.4, "stop_s":1.8}])
        self.assertIsNone(conclusion(data)["count"])
