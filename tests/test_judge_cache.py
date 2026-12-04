import hashlib
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from pushup_counter.judge_cache import judge_cached


class JudgeCacheTests(unittest.TestCase):
    def test_prior_paid_frame_review_is_reused(self):
        descriptor = ["digest", "api", "gpt-6.1-terra", 6, None,
                      "615bc756be7f987167e35992d4071b7b622b4a7bace259b6f222df583dd9c37a"]
        key = hashlib.sha256(json.dumps(descriptor).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch("pushup_counter.vision_judge.judge_video") as judge:
            directory = Path(tmp)
            (directory / (key + ".json")).write_text('{"status":"counted","count":4}')
            result = judge_cached(Path("clip"), "digest", "api", "gpt-6.1-terra", directory)
            self.assertEqual(result, {"status": "counted", "count": 4, "cached": True})
            judge.assert_not_called()

    def test_duplicates_share_one_call_and_failed_request_can_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            barrier = threading.Barrier(2)
            verdict = {"count": 1, "status": "counted", "end_times_s": [3], "reasons": []}
            def fake(*args, **kwargs):
                time.sleep(0.03)
                return dict(verdict)
            def run(name):
                barrier.wait(timeout=5)
                return judge_cached(Path(name), "same-content", "api", "model", directory)
            with patch("pushup_counter.vision_judge.judge_video", side_effect=fake) as reader:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(run, ["one.mp4", "two.mp4"]))
                self.assertEqual(reader.call_count, 1)
                self.assertEqual(sorted(r["cached"] for r in results), [False, True])
            failed = {"count": None, "status": "unresolved", "reasons": ["openai_http_503"]}
            with patch("pushup_counter.vision_judge.judge_video", side_effect=[failed, verdict]) as reader:
                for _ in range(2):
                    judge_cached(Path("file.mp4"), "different", "api", "model", directory)
                self.assertEqual(reader.call_count, 2)
