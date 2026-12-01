import json
import unittest
from pathlib import Path
from unittest.mock import patch

from pushup_counter import vision_judge as judge


def completion(cycles=(), verdict="counted", confidence="high", usage=None,
               variant="standard", variant_confidence="high", variant_evidence="both shoulders and supports visible"):
    value = {"cycles": [dict(zip(judge.PHASES, c)) for c in cycles],
             "verdict": verdict, "confidence": confidence, "reason": "torso rises",
             "exercise_variant": variant, "variant_confidence": variant_confidence, "variant_evidence": variant_evidence}
    return {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps(value)}
    ]}], "usage": usage}


def sample_sheets(total):
    for i in range(total):
        start = i * judge.CELLS
        yield judge.Sheet(start, start + judge.CELLS - 1, b"jpeg")


class JudgeTests(unittest.TestCase):
    def run_model(self, response):
        with patch.object(judge, "_sheets", return_value=sample_sheets(1)):
            return judge.judge_video(Path("private.mp4"), transport=lambda req, timeout: response)

    def test_grounded_count_time_and_usage(self):
        report = self.run_model(completion([(0, 3, 6), (6, 9, 12)],
                                usage={"input_tokens": 1000, "output_tokens": 200}))
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["end_times_s"], [1, 2])
        self.assertEqual(report["estimated_standard_usd"], 0.016)
        self.assertEqual(report["requests"], 1)

    def test_uncertain_keeps_observations(self):
        report = self.run_model(completion([(0, 3, 7)], "uncertain"))
        self.assertIsNone(report["count"])
        self.assertEqual(report["observed_cycles"], 1)
        self.assertEqual(report["confidence"], "low")

    def test_unobservable_does_not_count_as_zero(self):
        self.assertIsNone(self.run_model(completion([], confidence="low"))["count"])
        self.assertEqual(self.run_model(completion([]))["count"], 0)

    def test_visible_variant_survives_an_uncertain_count(self):
        report = self.run_model(completion([(0, 3, 7)], "uncertain", "low", variant="spiderman",
                                           variant_evidence="knee travels to the elbow and retracts"))
        self.assertIsNone(report["count"])
        self.assertEqual((report["exercise_variant"], report["variant_confidence"]), ("spiderman", "high"))
        self.assertIn("elbow", report["variant_evidence"])

    def test_missing_or_ungrounded_variant_invalidates_window(self):
        for key, bad in (("variant_confidence", None), ("variant_evidence", " "), ("exercise_variant", "guessed")):
            reply = completion([(0, 3, 7)])
            part = reply["output"][0]["content"][0]
            value = json.loads(part["text"])
            if bad is None:
                del value[key]
            else:
                value[key] = bad
            part["text"] = json.dumps(value)
            report = self.run_model(reply)
            self.assertIsNone(report["count"])
            self.assertEqual(report["exercise_variant"], "unclear")
            self.assertTrue(report["reasons"])

    def test_sequential_variants_and_idle_window(self):
        calls = iter([completion(variant="other"), completion([(21, 23, 24)], variant="narrow"),
                      completion([(43, 45, 50)], variant="single_leg")])
        with patch.object(judge, "SHEETS_PER_REQUEST", 1), patch.object(judge, "_sheets", return_value=sample_sheets(3)):
            report = judge.judge_video(Path("sample"), transport=lambda *_: next(calls))
        self.assertEqual((report["exercise_variant"], report["count"]), ("mixed", 2))

    def test_low_variant_confidence_does_not_invalidate_clear_cycles(self):
        report = self.run_model(completion([(0, 3, 7)], variant="narrow", variant_confidence="low",
                                           variant_evidence="hands are cut off"))
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["exercise_variant"], "unclear")

    def test_refusal_incomplete_and_out_of_bounds(self):
        for response in (
                {"status": "incomplete"},
                {"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal"}]}]},
                completion([(2, 1, 6)]), completion([(1, 2, 20)]), completion([(0, 3, 6), (5, 6, 9)])):
            with self.subTest(response=response):
                report = self.run_model(response)
                self.assertIsNone(report["count"])
                self.assertTrue(report["reasons"])

    def test_window_seam_and_input_privacy(self):
        payloads = []
        windows = [completion([(2, 4, 10)]), completion([(16, 19, 21)])]

        def send(req, timeout):
            payloads.append(req)
            return windows[len(payloads) - 1]

        with patch.object(judge, "SHEETS_PER_REQUEST", 1), patch.object(judge, "_sheets", return_value=sample_sheets(2)):
            report = judge.judge_video(Path("private.mp4"), fps=10, transport=send, instructions="Follow the chest.")
        self.assertEqual(report["end_times_s"], [1, 2.1])
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["sampled_frames"], 40)
        self.assertFalse(payloads[0]["store"])
        self.assertNotIn("private.mp4", json.dumps(payloads))
        self.assertIn("Follow the chest.", payloads[0]["instructions"])
        self.assertIn("20 through 39", payloads[1]["input"][0]["content"][0]["text"])
        self.assertEqual(len(payloads[1]["input"][0]["content"]), 3)
        self.assertIsNone(report["estimated_standard_usd"])

    def test_fast_sampling_keeps_a_slow_rep_across_the_request_boundary(self):
        # Samples 40..104 span a hold and a return in the second scoring interval.
        # At 12 fps the prior two sheets alone would start too late (index 60).
        replies = iter([completion(), completion([(40, 88, 104)])])
        with patch.object(judge, "SHEETS_PER_REQUEST", 5), patch.object(judge, "_sheets", return_value=sample_sheets(6)):
            report = judge.judge_video(Path("sample"), fps=12, transport=lambda *_: next(replies))
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["end_times_s"], [8.667])

    def test_failure_after_first_window_retains_evidence(self):
        calls = iter([completion([(0, 3, 6)]), {"status": "failed"}])
        with patch.object(judge, "SHEETS_PER_REQUEST", 1), patch.object(judge, "_sheets", return_value=sample_sheets(2)):
            report = judge.judge_video(Path("sample"), transport=lambda *args: next(calls))
        self.assertIsNone(report["count"])
        self.assertEqual(report["observed_cycles"], 1)
        self.assertIn("model_response_incomplete", report["reasons"])

    def test_no_key_skips_decoding(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), patch.object(judge, "_sheets") as decode:
            report = judge.judge_video(Path("sample"))
        decode.assert_not_called()
        self.assertEqual(report["reasons"], ["missing_openai_api_key"])
