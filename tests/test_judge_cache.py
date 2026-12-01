import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from pushup_counter.judge_cache import judge_cached


class JudgeCacheTests(unittest.TestCase):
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
