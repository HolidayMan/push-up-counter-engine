import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pushup_counter import timeline_judge as timeline


def pages(count=1):
    for i in range(count):
        yield timeline.Page(i * 160, (i + 1) * 160, b"jpeg")


def response(activity, events, *, complete=True, confidence="high", observed=None, variant=None,
             variant_confidence="high", tempo="moderate", cues="Visible hand support and lower body."):
    if variant is None:
        variant = {"pushups": "standard", "other": "other"}.get(activity, "unclear")
    value = {"activity": activity, "end_times_s": events, "complete": complete, "confidence": confidence,
             "exercise_variant": variant, "variant_evidence": cues, "variant_confidence": variant_confidence,
             "tempo": tempo, "reason": "A torso crossed the center strip.", "observed_cycles": len(events) if observed is None else observed}
    return {"status": "completed", "usage": {"input_tokens": 10, "output_tokens": 4},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(value)}]}]}


class TimelineTests(unittest.TestCase):
    def run_judge(self, reply):
        with patch.object(timeline, "_pages", return_value=pages()):
            return timeline.judge_timeline(Path("example.mp4"), transport=lambda req, timeout: reply)

    def test_partial_semantics_preserve_visible_cycles(self):
        for activity in ("unobservable", "periodic_only"):
            result = self.run_judge(response(activity, [1.2, 2.2, 4]))
            self.assertIsNone(result["count"])
            self.assertEqual(result["observed_cycles"], 3)
            self.assertEqual(result["activity"], activity)

    def test_pushups_require_complete_evidence(self):
        result = self.run_judge(response("pushups", [1.1, 2.2]))
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["usage"], {"input_tokens": 10, "output_tokens": 4})
        result = self.run_judge(response("pushups", [1.1, 2.2], complete=False))
        self.assertIsNone(result["count"])
        self.assertEqual(result["observed_cycles"], 2)

    def test_invalid_times_and_counts_are_unresolved(self):
        for r in (response("pushups", [1., 1.]), response("pushups", [10.01]),
                  response("pushups", [1.], observed=2), response("other", [2.])):
            with self.subTest(reply=r):
                self.assertIsNone(self.run_judge(r)["count"])

    def test_fully_observed_other_and_static_plank_can_vote_zero(self):
        for activity in ("other", "pushups"):
            for complete, conf, expected in ((True, "high", 0), (False, "high", None), (True, "medium", None)):
                with self.subTest(activity=activity, complete=complete, confidence=conf):
                    r = self.run_judge(response(activity, [], complete=complete, confidence=conf,
                                                variant="unclear", tempo="unknown"))
                    self.assertEqual(r["count"], expected)

    def test_rotation_profile_survives_count_uncertainty(self):
        r = self.run_judge(response("pushups", [1.8, 4], variant="rotation", cues="Repeated shoulder rolls.",
                                    tempo="slow", complete=False))
        self.assertEqual((r["exercise_variant"], r["tempo"]), ("rotation", "slow"))
        self.assertIsNone(r["count"])
        self.assertEqual(r["observed_cycles"], 2)
        self.assertEqual(r["variant_evidence"], "Repeated shoulder rolls.")

    def test_unreliable_variant_does_not_invent_standard(self):
        r = self.run_judge(response("pushups", [2], variant="standard", variant_confidence="low"))
        self.assertEqual(r["count"], 1)
        self.assertEqual((r["exercise_variant"], r["variant_confidence"]), ("unclear", "low"))

    def test_changed_variants_and_tempos(self):
        replies = iter([response("pushups", [1], variant="rotation", tempo="slow"),
                        response("pushups", [13], variant="spiderman", tempo="fast")])
        with patch.object(timeline, "PAGES_PER_REQUEST", 1), patch.object(timeline, "_pages", return_value=pages(2)):
            r = timeline.judge_timeline(Path("test"), transport=lambda *_: next(replies))
        self.assertEqual((r["exercise_variant"], r["tempo"], r["count"]), ("mixed", "variable", 2))

    def test_invalid_or_partial_transport_result_does_not_classify(self):
        replies = iter([response("pushups", [1], variant="rotation"), response("pushups", [12], variant="bad")])
        with patch.object(timeline, "PAGES_PER_REQUEST", 1), patch.object(timeline, "_pages", return_value=pages(2)):
            r = timeline.judge_timeline(Path("test"), transport=lambda *_: next(replies))
        self.assertEqual(r["exercise_variant"], "unclear")
        self.assertIsNone(r["count"])
        self.assertIn("invalid_exercise_profile", r["reasons"])

    def test_preflight_duration_budget_sends_nothing(self):
        with patch.object(timeline, "PAGES_PER_REQUEST", 1), patch.object(timeline, "_pages", return_value=pages(2)):
            result = timeline.judge_timeline(Path("sample"), max_requests=1, transport=self.fail)
        self.assertEqual(result["requests"], 0)
        self.assertEqual(result["reasons"], ["timeline_duration_budget"])

    def test_idle_then_active_windows(self):
        replies = iter([response("other", []), response("pushups", [12.1])])
        with patch.object(timeline, "PAGES_PER_REQUEST", 1), patch.object(timeline, "_pages", return_value=pages(2)):
            result = timeline.judge_timeline(Path("sample"), transport=lambda *_: next(replies))
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["activity"], "pushups")
        self.assertEqual(result["requests"], 2)

    def test_lookahead_and_last_frame(self):
        def fake_frames(path):
            yield from range(329)
        def record(data, first, start, stop):
            return first, start, stop, data[-1]
        with patch.object(timeline, "_frames", fake_frames), patch.object(timeline, "_draw_page", record):
            result = list(timeline._pages(Path("example")))
        self.assertEqual(result, [(0, 0, 160, 175), (144, 160, 320, 328), (304, 320, 329, 328)])

    def test_shadow_lift_keeps_black_and_has_a_single_curve(self):
        data = np.full((2, timeline.SIDE, timeline.SIDE, 3), 9, np.uint8)
        data[:, 10, 10] = 0
        data[1, 20, 20] = 30
        result, gamma = timeline._expose(data)
        self.assertLess(gamma, 1)
        self.assertEqual(int(result[0, 10, 10, 0]), 0)
        self.assertEqual(int(result[0, 72, 72, 0]), int(result[1, 72, 72, 0]))
        self.assertGreater(int(result[1, 20, 20, 0]), int(result[0, 20, 20, 0]))
