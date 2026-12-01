import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pushup_counter.crop_judge import FPS, SIDE, _match, _parse, aperture, judge_crop, narrow_view_present
from pushup_counter.timeline_judge import Page
from pushup_counter.visibility import judge_visibility
from pushup_counter.vision_judge import VisionFailure


def context(confidence):
    return {
        "activity_context": "supported_exercise",
        "coverage": "continuous",
        "confidence": confidence,
        "explanation": "Shoulder moves in a supported position.",
        "hidden_intervals_s": [],
    }


def response(reading):
    return {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(reading)}]}],
    }


class CropJudgeTests(unittest.TestCase):
    def test_selects_sustained_opposing_mattes_only(self):
        image = np.zeros((36, 36, 3), dtype=np.uint8)
        image[:, 12:24] = 90
        self.assertEqual(aperture(image), (12, 0, 24, 36))
        self.assertTrue(narrow_view_present([image] * 8))
        single_sided = image.copy()
        single_sided[:, 24:] = 90
        self.assertIsNone(aperture(single_sided))
        self.assertFalse(narrow_view_present([image] + [single_sided] * 5))
        self.assertIsNone(aperture(np.zeros_like(image)))

    def test_unrelated_or_featureless_crop_does_not_localize(self):
        rng = np.random.default_rng(42)
        scene = rng.integers(30, 240, (SIDE, SIDE, 3), dtype=np.uint8)
        unrelated = rng.integers(30, 240, (SIDE, 100, 3), dtype=np.uint8)
        self.assertIsNone(_match(unrelated, scene))
        self.assertIsNone(_match(np.zeros_like(unrelated), scene))

    def test_retains_weakest_confidence_across_complete_windows(self):
        outcomes = [
            response({**context("high"), "complete": True,
                      "cycles": [{"top_before": 0, "bottom": 5, "top_after": 10}]}),
            response({**context("low"), "complete": True, "cycles": []}),
        ]
        def frames(_path):
            yield from range(16 * FPS + 1)
        with (patch("pushup_counter.crop_judge._frames", side_effect=frames),
              patch("pushup_counter.crop_judge._images", return_value=[])):
            result = judge_crop(Path("clip"), transport=lambda req, timeout: outcomes.pop(0))
        self.assertIsNone(result["count"])
        self.assertEqual(result["observed_cycles"], 1)
        self.assertEqual(result["visibility"]["confidence"], "low")
        self.assertEqual(result["requests"], 2)

        def pages(_path):
            yield from (Page(i * 16, (i + 1) * 16, b"photo") for i in range(9))
        answers = [response(context("high")), response(context("low"))]
        with patch("pushup_counter.visibility._pages", side_effect=pages):
            visibility = judge_visibility(Path("clip"), transport=lambda req, timeout: answers.pop(0))
        self.assertEqual(visibility["confidence"], "low")

    def test_invalid_or_overlapping_phase_indices_do_not_become_events(self):
        cycles = [{"top_before": 1, "bottom": 3, "top_after": 4}]
        data = {**context("high"), "complete": True, "cycles": cycles}
        self.assertEqual(_parse(response(data), 0, 0, 7)["cycles"], cycles)
        data["cycles"] = cycles + [{"top_before": 3, "bottom": 4, "top_after": 5}]
        with self.assertRaises(VisionFailure):
            _parse(response(data), 0, 0, 7)
