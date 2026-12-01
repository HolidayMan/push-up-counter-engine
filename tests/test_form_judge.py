import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from pushup_counter import form_judge as form


def reply(variant="standard", **changes):
    data = {
        "exercise_variant": variant,
        "variant_confidence": "high",
        "tempo": "moderate",
        "variant_evidence": "Limb positions are visible at the bottom and top of the rep.",
        "legs": "grounded_straight",
        "trunk": "square",
        "hands": "shoulder_width",
        "support": "level",
        **changes,
    }
    return {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(data)}]}
        ],
        "usage": {"input_tokens": 15, "output_tokens": 5},
    }


def motion_set():
    return {
        "confidence": "high",
        "events": [
            {"start_s": i * 2.0, "bottom_s": i * 2 + 0.6, "end_s": i * 2 + 1.0} for i in range(10)
        ],
    }


class FormTests(unittest.TestCase):
    def test_adjacent_low_phases_and_late_interval(self):
        windows = form._sample_windows(motion_set(), 20.0)
        self.assertEqual(len(windows), 4)
        a, b = windows[0][0], windows[1][0]
        self.assertEqual(b[2] - a[2], 2 * form.FPS)
        self.assertTrue(
            all(guided and list(indices) == sorted(indices) for indices, guided in windows)
        )
        self.assertLess(windows[0][0][2], form.FPS * 4)
        self.assertGreater(windows[-1][0][2], form.FPS * 15)

    def test_unreliable_motion_uniforms_and_short_clip(self):
        for confidence in ("low", "medium"):
            windows = form._sample_windows({"confidence": confidence, "events": []}, 0.1)
            self.assertEqual(len(windows), 1)
            indices, guided = windows[0]
            self.assertFalse(guided)
            self.assertTrue(all(0 <= i < 2 for i in indices))
        self.assertEqual(len(form._sample_windows({"confidence": "low"}, 25.0)), 4)

    def test_class_requires_visible_supporting_feature(self):
        self.assertEqual(form._parse(reply(legs="obscured"))["exercise_variant"], "unclear")
        self.assertEqual(
            form._parse(reply("spiderman", legs="lateral_knee_drive"))["exercise_variant"],
            "spiderman",
        )
        self.assertEqual(
            form._parse(reply("single_leg", legs="lateral_knee_drive"))["exercise_variant"],
            "unclear",
        )
        self.assertEqual(
            form._parse(reply("rotation", legs="obscured", trunk="side_roll"))["exercise_variant"],
            "rotation",
        )

    def test_crops_and_full_view(self):
        frame = np.ones((form.SIDE, form.SIDE, 3), np.uint8) * 90
        frames = {i: frame for i in range(8)}
        positions = {i: [(0.45, 0.5), (0.56, 0.67), (0.6, 0.81)] for i in range(8)}
        indices = tuple(range(8))
        self.assertIsNone(form._crop_bounds(indices, {}))
        self.assertEqual(len(form._crop_bounds(indices, positions)), 4)
        imgs = [Image.open(io.BytesIO(form._sheet(indices, frames, p))) for p in ({}, positions)]
        self.assertEqual(imgs[0].width, imgs[1].width)
        self.assertGreater(imgs[1].height, imgs[0].height)
        compare = form._bottom_sheet([(indices, True), (indices, True)], frames)
        self.assertEqual(Image.open(io.BytesIO(compare)).width, 2 * form.CELL)
        self.assertIsNone(form._bottom_sheet([(indices, False), (indices, False)], frames))

    def test_alternating_region_tracks_four_adjacent_phase_times_and_edges(self):
        motion = motion_set()
        for phase in ("top", "bottom"):
            motion["alternating_region"] = {
                "phase": phase,
                "x": 0.01,
                "y": 0.99,
                "area_fraction": 0.015,
            }
            selection = form._alternating_region(motion, 20.0)
            _, indices, box = selection
            field = "end_s" if phase == "top" else "bottom_s"
            self.assertEqual(
                list(indices), [round(e[field] * form.FPS) for e in motion["events"][3:7]]
            )
            self.assertEqual((box[0], box[3]), (0, form.SIDE))
            frames = {i: np.zeros((form.SIDE, form.SIDE, 3), np.uint8) for i in indices}
            self.assertEqual(
                Image.open(io.BytesIO(form._alternating_sheet(selection, frames))).width,
                4 * form.CELL,
            )
        motion["alternating_region"].update(phase="top", event_key="start_s")
        indices = form._alternating_region(motion, 20.0)[1]
        self.assertEqual(
            list(indices), [round(e["start_s"] * form.FPS) for e in motion["events"][3:7]]
        )
        motion["alternating_region"]["event_key"] = "bottom_s"
        self.assertIsNone(form._alternating_region(motion, 20.0))
        self.assertIsNone(form._alternating_region({"events": []}, 20.0))
        motion["alternating_region"]["x"] = 2.0
        self.assertIsNone(form._alternating_region(motion, 20.0))

    def test_single_request_without_candidate_count_or_basename(self):
        windows = form._sample_windows(motion_set(), 20.0)
        frame = np.zeros((form.SIDE, form.SIDE, 3), np.uint8)
        frames = {i: frame for indices, _ in windows for i in indices}
        observed = []

        def transport(req, timeout):
            observed.append(req)
            return reply("rotation", trunk="side_roll")

        with (
            patch.object(form, "_duration", return_value=20.0),
            patch.object(form, "_fetch", return_value=frames),
            patch.object(form, "_leg_positions", return_value={}),
        ):
            r = form.judge_form(
                Path("personal_clip.mp4"), {**motion_set(), "count": 55555}, transport=transport
            )
        self.assertEqual(r["status"], "classified")
        self.assertEqual(r["requests"], 1)
        self.assertEqual(r["usage"]["input_tokens"], 15)
        self.assertEqual(len(observed), 1)
        self.assertEqual(len(observed[0]["input"][0]["content"]), 6)
        for part in observed[0]["input"][0]["content"]:
            if part["type"] == "input_text":
                self.assertNotIn("55555", part["text"])
                self.assertNotIn("personal_clip", part["text"])
        self.assertNotIn("count", r)
