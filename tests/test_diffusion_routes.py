import json
import os
import unittest
from unittest.mock import patch

from flask import Flask

from diffusion_routes import register_diffusion_routes


URL = "/diffusion-lab/generate"
PAGES = "https://ericjnielson.github.io"
REQUEST = {"prompt": "What is a rainbow?", "size": 32}


class DiffusionRoutesTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.frames = 0
        self.fail = False

        def generate(prompt, size):
            self.calls.append((prompt, size))
            yield {"type": "ready", "offset": 5}
            if self.fail:
                raise RuntimeError("private model details")
            self.frames += 1
            yield {"type": "frame", "frame": {"answer": "A band of colors."}}

        app = Flask(__name__)
        app.testing = True
        register_diffusion_routes(app, generate=generate)
        self.client = app.test_client()

    @patch.dict(os.environ, K_SERVICE="test-service")
    def test_ready_arrives_before_first_pass_behind_cloud_run_tls(self):
        # Cloud Run accepts HTTPS but forwards HTTP to the application.
        with self.client.post(URL, json=REQUEST, headers={"Origin": "https://localhost"}) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "application/x-ndjson")
            self.assertTrue(response.cache_control.no_store)
            events = []
            for line in response.response:
                event = json.loads(line)
                if event["type"] == "ready":
                    self.assertEqual(self.frames, 0)
                events.append(event)
            self.assertEqual(events[-2], {"type": "ready", "offset": 5})
            self.assertEqual(events[-1]["frame"]["answer"], "A band of colors.")
        self.assertEqual(self.calls, [(REQUEST["prompt"], 32)])

    def test_supported_lengths_and_prompt_boundary(self):
        for size in (16, 32, 64):
            with self.subTest(size=size):
                data = {"size": size, "prompt": "a" * 240}
                with self.client.post(URL, json=data, buffered=True) as response:
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(self.calls[-1], (data["prompt"], size))

    def test_invalid_input_never_starts_inference(self):
        for payload in (
            [], {}, {"prompt": "Hello"}, {"size": 32},
            *({**REQUEST, "prompt": p} for p in ("", "  ", None, 42, "a" * 241)),
            *({**REQUEST, "size": s} for s in (0, 8, 128, "32", 32.0, True, [])),
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post(URL, json=payload).status_code, 400)
        for content_type, body, status in (
            ("text/plain", json.dumps(REQUEST), 415),
            ("application/json", "invalid", 400),
            ("application/json", " " * 4097, 413),
        ):
            response = self.client.post(URL, data=body, content_type=content_type)
            self.assertEqual(response.status_code, status)
        self.assertEqual(self.calls, [])

    def test_pages_preflight_and_post_allow_only_the_expected_origin(self):
        preflight = self.client.options(URL, headers={
            "Origin": PAGES,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertIn(preflight.status_code, (200, 204))
        self.assertEqual(preflight.headers["Access-Control-Allow-Origin"], PAGES)
        self.assertIn("POST", preflight.headers["Access-Control-Allow-Methods"])
        self.assertIn("content-type", preflight.headers["Access-Control-Allow-Headers"].lower())
        self.assertEqual(self.calls, [])
        with self.client.post(URL, json=REQUEST, headers={"Origin": PAGES}) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], PAGES)

    def test_untrusted_origins_are_rejected_before_inference(self):
        for origin in ("null", PAGES + ".example.org", "https://other.github.io"):
            with self.subTest(origin=origin):
                response = self.client.post(URL, json=REQUEST, headers={"Origin": origin})
                self.assertEqual(response.status_code, 403)
                self.assertNotIn("Access-Control-Allow-Origin", response.headers)
        self.assertEqual(self.calls, [])

    def test_disconnect_releases_the_busy_slot_without_draining_the_stream(self):
        with self.client.post(URL, json=REQUEST) as first:
            self.assertEqual(first.status_code, 200)
            busy = self.client.post(URL, json=REQUEST)
            self.assertEqual(busy.status_code, 429)
            self.assertGreater(int(busy.headers["Retry-After"]), 0)
        self.assertEqual(self.frames, 0)
        with self.client.post(URL, json=REQUEST, buffered=True) as retry:
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(self.frames, 1)

    @patch("diffusion_routes.MAX_STARTS_PER_MINUTE", 1)
    @patch("diffusion_routes.monotonic")
    def test_rate_limit_expires_and_timeout_releases_the_slot(self, clock):
        clock.return_value = 10
        with self.client.post(URL, json=REQUEST, buffered=True) as first:
            self.assertEqual(first.status_code, 200)
        blocked = self.client.post(URL, json=REQUEST)
        self.assertEqual(blocked.status_code, 429)
        self.assertEqual(blocked.get_json()["code"], "rate_limit")
        clock.return_value = 70
        with self.client.post(URL, json=REQUEST) as second:
            clock.return_value = 170
            self.assertEqual(json.loads(second.data.splitlines()[-1])["code"], "timeout")
        with self.client.post(URL, json=REQUEST, buffered=True) as retry:
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(self.frames, 2)

    def test_model_error_is_sanitized_and_a_new_run_can_start(self):
        self.fail = True
        with self.assertLogs(level="ERROR") as logs, self.client.post(URL, json=REQUEST) as response:
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(b"private model details", response.data)
            terminal = json.loads(response.data.splitlines()[-1])
            self.assertEqual(terminal["type"], "error")
            self.assertTrue(terminal["code"])
        self.assertNotIn("private model details", str(logs.output))
        self.assertNotIn(REQUEST["prompt"], str(logs.output))
        self.fail = False
        with self.client.post(URL, json=REQUEST, buffered=True) as retry:
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(self.frames, 1)
