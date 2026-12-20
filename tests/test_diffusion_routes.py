import json
import os
import unittest
from threading import Event, Thread
from unittest.mock import patch

from flask import Flask

from diffusion_routes import register_diffusion_routes


URL = "/diffusion-lab/generate"
PAGES = "https://ericjnielson.github.io"
REQUEST = {"prompt": "What is a rainbow?", "size": 32}
COMPARE = {**REQUEST, "mode": "compare"}
TIMED = {**COMPARE, "timed": True}


class DiffusionRoutesTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.frames = 0
        self.should_fail = False

        def generate(prompt, size):
            self.calls.append((prompt, size))
            yield {"type": "ready", "offset": 5}
            if self.should_fail:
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
            *({**REQUEST, "mode": m} for m in ("", "both", None, False, [], {})),
            *({**REQUEST, "timed": t} for t in (None, 0, 1, "true", [], {})),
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

    @patch("diffusion_routes.monotonic")
    def test_timed_single_excludes_preparation_and_retains_submillisecond_precision(self, clock):
        clock.return_value = 10

        def model(prompt, size):
            clock.return_value = 15
            yield {"type": "ready", "offset": 7}
            clock.return_value = 15.000125
            yield {"type": "frame", "frame": {"answer": "yes"}}

        app = Flask(__name__)
        register_diffusion_routes(app, generate=model)
        with app.test_client().post(URL, json={**REQUEST, "timed": True}) as response:
            self.assertEqual(list(map(json.loads, response.response)), [
                {"type": "starting"}, {"type": "ready", "offset": 7},
                {"type": "frame", "frame": {"answer": "yes", "elapsedMs": 0.125}},
            ])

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
        self.should_fail = True
        with self.assertLogs(level="ERROR") as logs, self.client.post(URL, json=REQUEST) as response:
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(b"private model details", response.data)
            terminal = json.loads(response.data.splitlines()[-1])
            self.assertEqual(terminal["type"], "error")
            self.assertTrue(terminal["code"])
        self.assertNotIn("private model details", str(logs.output))
        self.assertNotIn(REQUEST["prompt"], str(logs.output))
        self.should_fail = False
        with self.client.post(URL, json=REQUEST, buffered=True) as retry:
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(self.frames, 1)


class ComparisonRoutesTest(unittest.TestCase):
    def setUp(self):
        self.starts = []
        self.steps = []
        self.closed = []
        self.executions = 0
        self.lengths = {"d": 2, "a": 3}
        self.failure = None
        self.before_step = lambda name, step: None

        def model(name, offset):
            def generate(prompt, size):
                try:
                    self.starts.append((name, prompt, size))
                    if name == "a" and self.failure == "input":
                        yield {"type": "error", "code": "prompt_too_long"}
                        return
                    yield {"type": "ready", "offset": offset}
                    for n in range(1, self.lengths[name] + 1):
                        if name == "a" and self.failure == "truncated" and n == 2:
                            return
                        self.before_step(name, n)
                        self.steps.append((name, n))
                        frame = {"n": n}
                        if n == self.lengths[name]:
                            frame["answer"] = name
                        yield {"type": "frame", "frame": frame}
                    self.fail("A completed model was advanced again")
                finally:
                    self.closed.append(name)
            return generate

        def execute(fn, *args):
            self.executions += 1
            return fn(*args)

        app = Flask(__name__)
        app.testing = True
        register_diffusion_routes(app, generate=model("d", 7), autoregressive=model("a", 11),
                                  execute=execute)
        self.client = app.test_client()

    def test_paired_passes_are_incremental_and_use_the_same_input(self):
        with self.client.post(URL, json={**COMPARE, "prompt": "  Compare me  "}) as response:
            events = map(json.loads, response.response)
            self.assertEqual(next(events), {"type": "starting"})
            self.assertEqual(self.starts, [])
            self.assertEqual(next(events), {"type": "ready", "offset": 7, "autoregressiveOffset": 11})
            self.assertEqual(self.starts, [("d", "Compare me", 32), ("a", "Compare me", 32)])
            self.assertEqual(self.steps, [])
            self.assertEqual(next(events), {"type": "frame", "frame": {"n": 1}, "autoregressive": {"n": 1}})
            self.assertEqual(self.steps, [("d", 1), ("a", 1)])
            self.assertEqual(next(events)["frame"]["answer"], "d")
            self.assertEqual(next(events), {"type": "frame", "frame": None,
                                            "autoregressive": {"n": 3, "answer": "a"}})
            self.assertEqual(list(events), [])
            self.assertEqual(self.steps, [("d", 1), ("a", 1), ("d", 2), ("a", 2), ("a", 3)])
            self.assertEqual(self.executions, 7)

    def test_autoregressive_can_finish_first(self):
        self.lengths["a"] = 1
        with self.client.post(URL, json=COMPARE) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual(events[-2]["autoregressive"]["answer"], "a")
            self.assertEqual(events[-1], {"type": "frame", "frame": {"n": 2, "answer": "d"},
                                          "autoregressive": None})

    def test_both_modes_share_the_slot_and_disconnect_closes_both_models(self):
        with self.client.post(URL, json=COMPARE) as response:
            for event in map(json.loads, response.response):
                if event["type"] == "frame":
                    break
            self.assertEqual(self.client.post(URL, json=REQUEST).status_code, 429)
        self.assertCountEqual(self.closed, ["a", "d"])
        self.assertEqual(self.steps, [("d", 1), ("a", 1)])
        with self.client.post(URL, json={**REQUEST, "mode": "diffusion"}) as retry:
            self.assertEqual(retry.status_code, 200)
            events = list(map(json.loads, retry.response))
            self.assertEqual(events[-1], {"type": "frame", "frame": {"n": 2, "answer": "d"}})
            self.assertEqual(len(self.starts), 3)

    def test_too_long_for_either_tokenizer_aborts_before_any_pass(self):
        self.failure = "input"
        with self.client.post(URL, json=COMPARE) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual(events, [{"type": "starting"}, {"type": "error", "code": "prompt_too_long"}])
        self.assertEqual(self.steps, [])
        self.assertCountEqual(self.closed, ["d", "a"])

    def test_truncated_stream_reports_error_without_half_paired_frame(self):
        self.failure = "truncated"
        with self.assertLogs(level="ERROR"), self.client.post(URL, json=COMPARE) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual([e["type"] for e in events], ["starting", "ready", "frame", "error"])
            self.assertEqual(events[-1]["code"], "unavailable")
        self.assertCountEqual(self.closed, ["d", "a"])

    @patch("diffusion_routes.monotonic", side_effect=[0, 1, 2, 3, 95])
    def test_shared_deadline_is_checked_between_models(self, clock):
        with self.client.post(URL, json=COMPARE) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual(events[-1], {"type": "error", "code": "timeout"})
            self.assertEqual(self.steps, [("d", 1)])
        self.assertCountEqual(self.closed, ["d", "a"])

    def test_timed_models_stream_independently_in_either_order(self):
        for slow, fast in (("frame", "autoregressive"), ("autoregressive", "frame")):
            with self.subTest(slow=slow):
                waiting, release = Event(), Event()
                slow_name = "d" if slow == "frame" else "a"
                fast_name = "a" if slow == "frame" else "d"

                def before_step(name, n):
                    if name == slow_name:
                        waiting.set()
                        self.assertTrue(release.wait(2))
                    else:
                        self.assertTrue(waiting.wait(2))

                self.before_step = before_step
                with self.client.post(URL, json=TIMED) as response:
                    events = map(json.loads, response.response)
                    self.assertEqual(next(events), {"type": "starting"})
                    self.assertEqual(next(events), {"type": "ready", "offset": 7, "autoregressiveOffset": 11})
                    try:
                        first = [next(events) for _ in range(self.lengths[fast_name])]
                        self.assertTrue(all(e[slow] is None for e in first))
                        self.assertEqual(first[-1][fast]["answer"], fast_name)
                    finally:
                        release.set()
                    last = list(events)
                    self.assertTrue(all(e[fast] is None for e in last))
                    self.assertEqual(last[-1][slow]["answer"], slow_name)
                    times = [(e["frame"] or e["autoregressive"])["elapsedMs"] for e in first + last]
                    self.assertEqual(times, sorted(times))
        self.assertEqual(self.executions, 14)
        self.assertCountEqual(self.closed, ["d", "a"] * 2)

    @patch("diffusion_routes.MAX_STARTS_PER_MINUTE", 1)
    def test_timed_truncation_cleans_up_and_counts_towards_shared_rate_limit(self):
        self.failure = "truncated"
        with self.assertLogs(level="ERROR"), self.client.post(URL, json=TIMED) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual(events[-1], {"type": "error", "code": "unavailable"})
        self.assertCountEqual(self.closed, ["d", "a"])
        self.assertEqual(self.client.post(URL, json=REQUEST).get_json()["code"], "rate_limit")

    @patch("diffusion_routes.monotonic")
    def test_timed_pass_finishing_after_deadline_is_discarded(self, clock):
        clock.return_value = 1

        def expire(name, n):
            clock.return_value = 92

        self.before_step = expire
        with self.client.post(URL, json=TIMED) as response:
            events = list(map(json.loads, response.response))
            self.assertEqual([e["type"] for e in events], ["starting", "ready", "error"])
            self.assertEqual(events[-1]["code"], "timeout")
        self.assertCountEqual(self.closed, ["d", "a"])

    def test_timed_disconnect_holds_slot_until_in_flight_pass_stops(self):
        in_flight, release, joining = Event(), Event(), Event()

        class ObservedWorker(Thread):
            def join(self, *args, **kwargs):
                joining.set()
                return super().join(*args, **kwargs)

        def before_step(name, n):
            if name == "a":
                in_flight.set()
                self.assertTrue(release.wait(2))
            else:
                self.assertTrue(in_flight.wait(2))

        self.before_step = before_step
        self.lengths["d"] = 1
        with patch("diffusion_routes.Thread", ObservedWorker):
            response = self.client.post(URL, json=TIMED)
            events = map(json.loads, response.response)
            next(events)
            next(events)
            self.assertEqual(next(events)["frame"]["answer"], "d")
            disconnect = Thread(target=response.close)
            disconnect.start()
            try:
                self.assertTrue(joining.wait(2))
                self.assertEqual(self.client.post(URL, json=REQUEST).get_json()["code"], "busy")
            finally:
                release.set()
                disconnect.join(2)
        self.assertFalse(disconnect.is_alive())
        self.assertCountEqual(self.closed, ["d", "a"])
        self.assertEqual(self.steps, [("d", 1), ("a", 1)])
        with self.client.post(URL, json=COMPARE) as retry:
            self.assertEqual(retry.status_code, 200)
