import json
import os
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from pushup_counter import review_tier
from pushup_counter.vision_judge import VisionFailure, _openai

MODEL = "gpt-6.1-terra"
PAYLOAD = {"model": MODEL, "input": "synthetic-image-marker", "store": False}
SUCCESS = {"status": "completed", "service_tier": "default", "usage": {"input_tokens": 12, "output_tokens": 3}}
CAPACITY = {"error": {"type": "server_error", "code": "resource_unavailable"}}


@contextmanager
def server(replies):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, content = replies[len(calls) - 1]
            self.send_response(status)
            self.end_headers()
            if callable(content):
                content(self.wfile)
            else:
                self.wfile.write(json.dumps(content).encode())
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        http.timeout = 0.1
        thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            with patch.object(review_tier, "RESPONSES_URL", f"http://127.0.0.1:{http.server_port}/v1/responses"):
                yield calls
        finally:
            http.shutdown()
            thread.join()


class ReviewTierTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"PUSHUP_REVIEW_SERVICE_TIER": "flex"}))

    def test_flex_success_and_standard_only(self):
        for tier in ("flex", "default"):
            with self.subTest(tier=tier), patch.dict(os.environ, {"PUSHUP_REVIEW_SERVICE_TIER": tier}):
                result = dict(SUCCESS, service_tier=tier)
                with server([(200, result)]) as calls:
                    self.assertEqual(_openai(PAYLOAD, 2, "fixture-key"), result)
                    self.assertEqual(calls, [dict(PAYLOAD, service_tier=tier)])

    def test_one_standard_response_with_identical_evidence_and_safe_logs(self):
        for status, error in ((429, CAPACITY), (429, {"error": {"message": "Resource Unavailable"}}),
                              (400, {"error": {"param": "service_tier", "code": "unsupported_value"}})):
            with self.subTest(error=error), server([(status, error), (200, SUCCESS)]) as calls:
                with self.assertLogs(review_tier.LOG, "INFO") as logs:
                    self.assertEqual(_openai(PAYLOAD, 2, "fixture-key"), SUCCESS)
                self.assertEqual(calls, [dict(PAYLOAD, service_tier=t) for t in ("flex", "default")])
                line = logs.output[-1]
                self.assertIn("served=default", line)
                self.assertIn("input_tokens=12 output_tokens=3", line)
                self.assertNotIn("fixture-key", str(logs.output))
                self.assertNotIn(PAYLOAD["input"], str(logs.output))

    def test_rejections_do_not_replay(self):
        for status, error in ((401, CAPACITY), (403, CAPACITY), (408, CAPACITY), (500, CAPACITY),
                              (429, {}), (429, {"error": {"code": "rate_limit_exceeded", "message": "Resource Unavailable"}}),
                              (429, {"error": {"type": "insufficient_quota", "code": "resource_unavailable"}}),
                              (400, {"error": {"param": "model", "code": "unsupported_value"}}),
                              (400, {"error": {"param": "service_tier", "code": "invalid_request_error"}})):
            with self.subTest(status=status, error=error), server([(status, error)]) as calls:
                with self.assertRaisesRegex(VisionFailure, f"openai_http_{status}"):
                    _openai(PAYLOAD, 2, "fixture-key")
                self.assertEqual(len(calls), 1)
        with server([(429, CAPACITY), (429, CAPACITY)]) as calls:
            with self.assertRaisesRegex(VisionFailure, "openai_http_429"):
                _openai(PAYLOAD, 2, "fixture-key")
            self.assertEqual(len(calls), 2)

    def test_ambiguous_timeout_including_slow_body_never_replays(self):
        import pycurl  # Load the optional TLS library before measuring network latency.
        self.assertTrue(pycurl.version)

        def drip(stream):
            for _ in range(30):
                try:
                    stream.write(b" ")
                    stream.flush()
                except OSError:
                    break
                time.sleep(0.02)
        with server([(200, drip)]) as calls:
            start = time.monotonic()
            with self.assertRaisesRegex(VisionFailure, "openai_connection_error"):
                _openai(PAYLOAD, 0.12, "fixture-key")
            self.assertLess(time.monotonic() - start, 0.5)
            self.assertEqual(len(calls), 1)

    def test_expired_shared_deadline_prevents_second_post(self):
        with server([(429, CAPACITY)]) as calls, patch.object(review_tier, "time") as clock:
            clock.monotonic.side_effect = [10, 10, 13]
            with self.assertRaisesRegex(VisionFailure, "openai_deadline_exceeded"):
                _openai(PAYLOAD, 2, "fixture-key")
            self.assertEqual(len(calls), 1)

    def test_unconfigured_engine_and_other_models_keep_original_request(self):
        for setting, model in (("", MODEL), ("flex", "gpt-6.2-astra")):
            with patch.dict(os.environ, {"PUSHUP_REVIEW_SERVICE_TIER": setting}), patch(
                "pushup_counter.vision_judge.urlopen"
            ) as send:
                send.return_value.__enter__.return_value.read.return_value = b'{"status":"completed"}'
                payload = dict(PAYLOAD, model=model)
                self.assertEqual(_openai(payload, 7, "fixture-key")["status"], "completed")
                request, = send.call_args.args
                self.assertEqual(json.loads(request.data), payload)
                self.assertEqual(send.call_args.kwargs, {"timeout": 7})
