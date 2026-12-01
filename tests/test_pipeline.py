import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pushup_counter.pipeline import agree, analyze, conclusion, discover, event_match, run


def result(times, quality="high"):
    return {"count": len(times), "end_times_s": times, "confidence": quality, "status": "counted"}


class DecisionTests(unittest.TestCase):
    def test_confirm_edge_returns_under_the_group_rule(self):
        times = [1., 2., 3., 4.]
        local = {"observed_cycles": 4, "end_times_s": times, "confidence": "high"}
        evidence = {"pose": {}, "motion": {},
                    "visibility": {"status": "classified", "activity_context": "unidentified",
                                   "coverage": "indeterminate", "hidden_intervals_s": []},
                    "border_motion": local, "border_presence": local, "border_frames": result(times)}
        measured = conclusion(evidence)
        self.assertEqual(measured["count"], 4)
        self.assertEqual(measured["quorum"]["confirmed_by"], ["motion", "vision"])
        self.assertEqual(measured["visibility"]["coverage"], "brief_phase_exits")
        for change in (
                {"border_frames": {}},  # Two contour measurements alone have one vote.
                {"border_frames": result([1., 2., 3., 5.])},
                {"border_motion": dict(local, hidden_intervals_s=[[1., 3.]])},
                {"border_presence": dict(local, extended_absence_intervals_s=[[1., 3.]])},
                {"border_presence": dict(local, end_times_s=[1., 2., 3., 5.])},
                {"motion": {"visibility_probe": {"featureless_intervals_s": [[1., 3.]]}}},
                {"visibility": dict(evidence["visibility"], coverage="possible_hidden_reps")},
                {"visibility": dict(evidence["visibility"], shared_with="frames"),
                 "timeline": {"activity": "unobservable"}},
                {"timeline": {"activity": "other", "confidence": "high"}}):
            with self.subTest(change=change):
                self.assertIsNone(conclusion(dict(evidence, **change))["count"])

    def test_two_measured_absences_prevent_an_estimate_across_a_blind_gap(self):
        data = {"pose": {}, "motion": {},
                "frames": {**result([1., 7.]), "observations": ["torso"]},
                "border_motion": {"observed_cycles": 1, "hidden_intervals_s": [[2., 6.]]},
                "border_presence": {"extended_absence_intervals_s": [[2.1, 6.1]]}}
        decision = conclusion(data)
        self.assertEqual((decision["status"], decision["estimate"], decision["observed_motion_cycles"]),
                         ("unresolved", None, 1))
        self.assertEqual(decision["visibility"]["hidden_intervals_s"], [{"start_s": 2.1, "stop_s": 6.}])

    def test_equal_totals_with_a_missed_and_extra_event_disagree(self):
        a = result([1, 2, 3, 4])
        b = result([1.1, 2.2, 4, 5])
        self.assertFalse(agree(a, b))
        self.assertEqual(event_match(a, b)["matched"], 3)

    def test_clear_local_evidence(self):
        a, b = result([1, 2, 3]), result([1.1, 2, 3.2])
        self.assertEqual(conclusion({"pose": a, "motion": b})["count"], 3)

    def test_offscreen_repetitions_stay_estimates(self):
        weak_pose = {"count": None, "visible_fraction": 0.05, "end_times_s": []}
        motion = {**result([1, 2, 3], "low"), "reasons": ["motion_concentrated_at_edge_or_small_region"]}
        visual = result([1.1, 2, 3.1])
        decision = conclusion({"pose": weak_pose, "motion": motion, "frames": visual,
                               "timeline": {**visual, "activity": "pushups", "observations": ["cropped"]}})
        self.assertIsNone(decision["count"])
        self.assertEqual(decision["estimate"], 3)

    def test_unknown_does_not_turn_into_zero(self):
        unknown = {"count": None, "end_times_s": []}
        self.assertEqual(conclusion({"pose": unknown, "motion": unknown})["status"], "unresolved")

    def test_multiple_readings_from_one_model_have_one_vote(self):
        weak = {"count": None, "end_times_s": []}
        frames = result([1, 2, 3])
        data = {"pose": weak, "motion": weak, "frames": frames, "frames_initial": frames,
                "form": frames, "timeline": {**frames, "activity": "pushups", "observations": ["person"]}}
        decision = conclusion(data)
        self.assertIsNone(decision["count"])
        self.assertEqual(decision["quorum"]["votes"], {"pose": None, "motion": None, "vision": 3})
        self.assertEqual(decision["quorum"]["support_for_estimate"], ["vision"])

    def test_two_confirmations_with_a_dissent_and_two_sources_for_zero(self):
        decision = conclusion({"pose": result([1, 2, 3]), "motion": result([1, 2]),
                               "frames": result([1, 2])})
        self.assertEqual(decision["count"], 2)
        self.assertEqual(decision["quorum"]["confirmed_by"], ["motion", "vision"])
        empty = {"count": None, "end_times_s": []}
        data = {"pose": result([]), "motion": empty, "timeline": {**result([]), "activity": "other"}}
        self.assertEqual(conclusion(data)["count"], 0)
        data["pose"] = empty
        self.assertIsNone(conclusion(data)["count"])

    def test_visual_conflict_abstains_and_motion_alone_cannot_score(self):
        data = {"pose": result([1, 2, 3]), "motion": result([1, 2]),
                "timeline": result([1, 2, 3]), "frames": result([1, 2])}
        decision = conclusion(data)
        self.assertIsNone(decision["count"])
        self.assertIsNone(decision["quorum"]["votes"]["vision"])

    def test_timestamp_tolerance_follows_local_pace(self):
        pose = result([1, 2, 3, 4, 5, 7, 10])
        flow = result([1, 2, 3, 4, 5, 7.3, 10.7])
        self.assertTrue(agree(pose, flow))
        self.assertFalse(agree(pose, result([1, 2, 3, 4, 5.8, 7.3, 10.7])))

    def test_malformed_events_are_not_votes(self):
        for bad in ([2, 1], [1, float("nan")], [1, 1], [-1, 2]):
            with self.subTest(bad=bad):
                self.assertFalse(agree(result(bad), result(bad)))
        data = {"pose": result([1, 2, 3]), "motion": result([1.1, 2, 3.2]), "frames": result([1, 2, 3])}
        self.assertEqual(conclusion(data)["quorum"]["confirmations"], 3)

    def test_one_missing_event_in_a_long_set_goes_to_judge(self):
        a = result(list(range(1, 41)))
        b = result(list(range(1, 40)) + [44])
        self.assertFalse(agree(a, b))

    def test_missing_judge_is_a_technical_failure_not_a_semantic_veto(self):
        a = {**result([1, 2, 3]), "observations": ["plank"]}
        failure = {"count": None, "activity": "unobservable", "reasons": ["openai_http_401"]}
        self.assertEqual(conclusion({"pose": a, "motion": a, "frames": a, "timeline": failure})["count"], 3)

    def test_moving_shape_has_no_pushup_estimate(self):
        weak = {"count": None, "end_times_s": []}
        data = {"pose": weak, "motion": result([1, 2, 3]), "frames": weak,
                "timeline": {**weak, "activity": "periodic_only", "observations": ["oscillation"]}}
        d = conclusion(data)
        self.assertIsNone(d["estimate"])
        self.assertEqual(d["observed_motion_cycles"], 3)

    def test_refined_exercise_can_request_more_frames_without_extra_votes(self):
        slow = {**result([1, 3]), "exercise_variant": "standard", "variant_confidence": "high",
                "tempo": "slow", "activity": "pushups", "observations": ["whole clip"]}
        dense = {**slow, "exercise_variant": "spiderman", "variant_evidence": "knee to elbow"}
        form = {"status": "unresolved", "exercise_variant": "unclear", "variant_confidence": "low",
                "observations": ["foot obscured"], "reasons": ["ambiguous_exercise_form"]}
        def judge(*args, strategy, **kwargs):
            return {"timeline": slow, "form": form, "frames": dense}[strategy]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"video.mp4"
            p.touch()
            with (patch("pushup_counter.pipeline.probe", return_value={"duration_s": 5}),
                  patch("pushup_counter.pipeline.count_pose", return_value=result([1, 3])),
                  patch("pushup_counter.pipeline.propose_motion", return_value=result([1, 3])),
                  patch("pushup_counter.pipeline.judge_cached", side_effect=judge) as reader):
                row = analyze(p, root, "api", "model", root, False, False)
            rates = [call.kwargs["fps"] for call in reader.call_args_list if call.kwargs["strategy"] == "frames"]
            self.assertEqual(rates, [4, 6])
            self.assertEqual(row["exercise_variant"], "spiderman")
            self.assertEqual(row["quorum"]["confirmations"], 3)
            self.assertNotIn("technical_errors", row)

    def test_alternating_sides_trigger_form_check_even_with_a_clear_grip(self):
        events = result([1, 2, 3])
        timeline = dict(events, exercise_variant="wide", variant_confidence="high", tempo="moderate")
        form = {"exercise_variant": "rotation", "variant_confidence": "high"}
        motion = dict(events, alternating_region={"phase": "top"})
        def judge(*args, strategy, **kwargs):
            return {"timeline": timeline, "frames": timeline, "form": form}[strategy]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "set.mp4"
            path.touch()
            with (patch("pushup_counter.pipeline.probe", return_value={"duration_s": 4}),
                  patch("pushup_counter.pipeline.count_pose", return_value=events),
                  patch("pushup_counter.pipeline.propose_motion", return_value=motion),
                  patch("pushup_counter.pipeline.judge_cached", side_effect=judge)):
                row = analyze(path, root, "codex", "model", root, False, False)
        self.assertEqual(row["exercise_variant"], "rotation")
        self.assertEqual(row["quorum"]["confirmations"], 3)

    def test_folder_and_new_arrival(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"one.MP4").touch()
            (root/"readme.txt").touch()
            later = root/"nested"/"two.mov"
            self.assertEqual(discover(root), [root/"one.MP4"])
            def fake(path, *args):
                later.parent.mkdir(exist_ok=True)
                if not later.exists():
                    later.touch()
                return {"file": path.name, "status": "counted", "count": 0}
            with patch("pushup_counter.pipeline.analyze", side_effect=fake):
                rows = run(root, root/"report.json", backend="offline")["videos"]
            self.assertEqual({r["file"] for r in rows}, {"one.MP4", "two.mov"})

    def test_corrupt_file_does_not_call_a_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "broken.mp4"
            path.write_bytes(b"corrupt")
            with patch("pushup_counter.pipeline.judge_cached") as judge:
                self.assertEqual(analyze(path, root, "api", "model", root, False, False)["status"], "error")
                judge.assert_not_called()
