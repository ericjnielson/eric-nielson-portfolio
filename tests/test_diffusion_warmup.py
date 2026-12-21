"""Model setup must share cached sessions without spending a generation slot."""

import os
import unittest
from functools import lru_cache
from threading import Event, Thread
from unittest.mock import Mock, patch

from flask import Flask

from diffusion_routes import PAGES_ORIGIN, WARMUP_RETRY_SECONDS, register_diffusion_routes


WARMUP = "/diffusion-lab/warmup"
GENERATE = "/diffusion-lab/generate"
REQUEST = {"prompt": "What is a rainbow?", "size": 32, "mode": "compare", "timed": True}


class DiffusionWarmupTest(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.testing = True
        self.loads = []
        self.inference = []
        self.before_load = lambda name: None

        def model(name):
            @lru_cache(maxsize=1)
            def load():
                self.loads.append(name)
                self.before_load(name)
                return object()

            def generate(prompt, size):
                load()
                yield {"type": "ready", "offset": 7}
                self.inference.append((name, prompt))
                yield {"type": "frame", "frame": {"answer": name}}

            return load, generate

        diffusion, generate = model("diffusion")
        autoregressive, compare = model("autoregressive")
        for name, loader in (("load_diffusion", diffusion), ("load_autoregressive", autoregressive)):
            stub = patch("diffusion_routes." + name, loader)
            stub.start()
            self.addCleanup(stub.stop)
        self.execute = Mock(side_effect=lambda func, *args: func(*args))
        register_diffusion_routes(self.app, generate=generate, autoregressive=compare, execute=self.execute)
        self.client = self.app.test_client()

    @patch("diffusion_routes.MAX_STARTS_PER_MINUTE", 1)
    def test_repeated_warmup_reuses_both_sessions_without_prompts_or_quota(self):
        for _ in range(4):
            response = self.client.post(WARMUP, json={})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json(), {"ready": True})
            self.assertTrue(response.cache_control.no_store)
        self.assertEqual(self.loads, ["diffusion", "autoregressive"])
        self.assertEqual(self.inference, [])
        self.assertEqual(self.execute.call_count, 1)
        with self.client.post(GENERATE, json=REQUEST, buffered=True) as run:
            self.assertEqual(run.status_code, 200)
            self.assertEqual(run.data.count(b'"answer"'), 2)
        self.assertEqual(self.loads, ["diffusion", "autoregressive"])
        self.assertEqual(self.client.post(GENERATE, json=REQUEST).get_json()["code"], "rate_limit")
        self.assertEqual(self.client.post(WARMUP, json={}).status_code, 200)

    @patch.dict(os.environ, K_SERVICE="test")
    def test_origin_checks_empty_body_and_pages_preflight(self):
        self.assertEqual(self.client.get(WARMUP).status_code, 405)
        self.assertEqual(self.client.post(WARMUP, data="{}").status_code, 415)
        self.assertEqual(self.client.post(WARMUP, json=REQUEST).status_code, 400)
        self.assertEqual(self.client.post(WARMUP, json={}, headers={"Origin": "https://other.test"}).status_code, 403)
        response = self.client.options(WARMUP, headers={"Origin": PAGES_ORIGIN})
        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], PAGES_ORIGIN)
        self.assertEqual(self.loads, [])
        self.assertEqual(self.client.post(WARMUP, json={}, headers={"Origin": "https://localhost"}).status_code, 200)

    def test_early_prompt_and_second_visitor_share_one_initialization(self):
        entered, release = Event(), Event()

        def hold(name):
            if name == "diffusion":
                entered.set()
                self.assertTrue(release.wait(4))

        self.before_load = hold
        results = []

        def submit(path, body):
            with self.app.test_client() as client:
                with client.post(path, json=body, buffered=True) as response:
                    results.append((response.status_code, response.data.count(b'"answer"')))

        first = Thread(target=submit, args=(WARMUP, {}))
        second = Thread(target=submit, args=(WARMUP, {}))
        prompt = Thread(target=submit, args=(GENERATE, REQUEST))
        first.start()
        try:
            self.assertTrue(entered.wait(2))
            second.start()
            prompt.start()
            prompt.join(.1)
            self.assertTrue(prompt.is_alive())
            self.assertEqual(self.loads, ["diffusion"])
            self.assertEqual(self.inference, [])
        finally:
            release.set()
            for worker in (first, second, prompt):
                if worker.ident is not None:
                    worker.join(4)
        self.assertCountEqual(results, [(200, 0), (200, 0), (200, 2)])
        self.assertEqual(self.loads, ["diffusion", "autoregressive"])

    def test_warmup_can_finish_during_an_open_generation_stream(self):
        with self.client.post(GENERATE, json=REQUEST) as run:
            events = iter(run.response)
            self.assertIn(b'"starting"', next(events))
            self.assertIn(b'"ready"', next(events))
            self.assertEqual(self.client.post(WARMUP, json={}).get_json(), {"ready": True})
            self.assertEqual(self.inference, [])
            self.assertEqual(self.client.post(GENERATE, json=REQUEST).status_code, 429)
        self.assertEqual(self.loads, ["diffusion", "autoregressive"])

    @patch("diffusion_routes.monotonic")
    def test_failed_preload_is_sanitized_and_does_not_block_on_demand_retry(self, clock):
        clock.return_value = 10

        def fail(name):
            if name == "autoregressive":
                raise RuntimeError("private file name")

        self.before_load = fail
        with self.assertLogs(level="WARNING") as logs:
            first = self.client.post(WARMUP, json={})
        self.assertEqual(first.status_code, 503)
        self.assertEqual(first.get_json(), {"ready": False})
        self.assertNotIn("private file name", str(logs.output))
        self.before_load = lambda name: None
        self.assertEqual(self.client.post(WARMUP, json={}).status_code, 503)
        self.assertEqual(len(self.loads), 2)
        with self.client.post(GENERATE, json=REQUEST, buffered=True) as run:
            self.assertEqual(run.data.count(b'"answer"'), 2)
        self.assertEqual(self.client.post(WARMUP, json={}).get_json(), {"ready": True})
        self.assertEqual(self.loads, ["diffusion", "autoregressive", "autoregressive"])

    @patch("diffusion_routes.monotonic")
    def test_failed_warmup_retries_after_cooldown(self, clock):
        clock.return_value = 10
        self.before_load = Mock(side_effect=RuntimeError)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.client.post(WARMUP, json={}).status_code, 503)
        self.before_load = lambda name: None
        clock.return_value += WARMUP_RETRY_SECONDS - 1
        self.assertEqual(self.client.post(WARMUP, json={}).status_code, 503)
        clock.return_value += 1
        self.assertEqual(self.client.post(WARMUP, json={}).get_json(), {"ready": True})
        self.assertEqual(self.loads, ["diffusion", "diffusion", "autoregressive"])
