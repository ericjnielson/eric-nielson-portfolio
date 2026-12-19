import os
import unittest
from unittest.mock import patch

from flask import Flask

from feedback_roadmap import recorded_sample
from feedback_roadmap_routes import register_feedback_roadmap_routes


class FeedbackRoadmapRoutesTest(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.testing = True
        register_feedback_roadmap_routes(self.app)
        self.client = self.app.test_client()
        self.url = "/feedback-to-roadmap/evaluate"
        self.base_url = "http://localhost"
        self.payload = {"items": [{"source": "support", "text": "The report export is blocked."}]}
        self.headers = {"Origin": self.base_url}

    def test_public_page_renders_the_recorded_sample(self):
        with patch("feedback_roadmap_routes.render_template", return_value="workbench") as render:
            response = self.client.get("/feedback-to-roadmap")

        example, result = recorded_sample()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(render.call_args.args, ("feedback_roadmap.html",))
        self.assertEqual(render.call_args.kwargs["example"], example)
        self.assertEqual(render.call_args.kwargs["recorded"], result)
        self.assertFalse(render.call_args.kwargs["allow_preview_key"])

    def test_default_public_post_is_closed_even_with_supplied_key(self):
        with patch("feedback_roadmap_routes.evaluate_feedback") as evaluate:
            response = self.client.post(
                self.url,
                base_url=self.base_url,
                json=self.payload,
                headers={**self.headers, "X-Portfolio-Preview-Key": "test-only"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        evaluate.assert_not_called()

    def test_local_opt_in_is_same_origin_loopback_only(self):
        self.app.config["FEEDBACK_ROADMAP_LOCAL_PREVIEW"] = True
        with patch("feedback_roadmap_routes.evaluate_feedback") as evaluate:
            wrong_origin = self.client.post(
                self.url, base_url=self.base_url, json=self.payload, headers={"Origin": "https://elsewhere.invalid"},
            )
            remote = self.client.post(
                self.url, base_url=self.base_url, json=self.payload, headers=self.headers,
                environ_overrides={"REMOTE_ADDR": "192.0.2.9"},
            )
            public_host = self.client.post(
                self.url, base_url="https://example.invalid", json=self.payload,
                headers={"Origin": "https://example.invalid"},
            )

        self.assertEqual(wrong_origin.status_code, 403)
        self.assertEqual(remote.status_code, 404)
        self.assertEqual(public_host.status_code, 404)
        evaluate.assert_not_called()

    def test_same_origin_preview_accepts_a_transient_key_without_returning_it(self):
        self.app.config["FEEDBACK_ROADMAP_LOCAL_PREVIEW"] = True
        assessment = {"items": []}
        with patch("feedback_roadmap_routes.evaluate_feedback", return_value=assessment) as evaluate:
            response = self.client.post(
                self.url, base_url=self.base_url, json=self.payload,
                headers={**self.headers, "X-Portfolio-Preview-Key": "transient-test-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), assessment)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertNotIn(b"transient-test-key", response.data)
        evaluate.assert_called_once_with(self.payload, "transient-test-key")

    def test_same_origin_preview_rejects_wrong_media_type_or_oversized_batch(self):
        self.app.config["FEEDBACK_ROADMAP_LOCAL_PREVIEW"] = True
        with patch("feedback_roadmap_routes.evaluate_feedback") as evaluate:
            not_json = self.client.post(
                self.url, base_url=self.base_url, data="not JSON", headers=self.headers,
            )
            oversized = self.client.post(
                self.url, base_url=self.base_url, data=" " * (160 * 1024 + 1),
                content_type="application/json", headers=self.headers,
            )

        self.assertEqual(not_json.status_code, 415)
        self.assertEqual(oversized.status_code, 413)
        evaluate.assert_not_called()

    def test_missing_local_preview_key_uses_a_safe_error(self):
        self.app.config["FEEDBACK_ROADMAP_LOCAL_PREVIEW"] = True
        with patch.dict(os.environ, {"FEEDBACK_ROADMAP_API_KEY": "", "GEMINI_API_KEY": ""}):
            response = self.client.post(self.url, base_url=self.base_url, json=self.payload, headers=self.headers)
        self.assertEqual(response.status_code, 503)
        self.assertIn("API key", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
