"""Serve the recorded public demo and optional live local evaluation."""

from ipaddress import ip_address
import os
from urllib.parse import urlsplit

from flask import current_app, jsonify, make_response, render_template, request, url_for

from feedback_roadmap import (
    MODEL, SOURCES, THEMES, DecisionServiceError, evaluate_feedback, recorded_sample,
)


# Allow all 16 notes even if JSON serialization escapes every Unicode character.
_MAX_BODY_BYTES = 160 * 1024
_LOCAL_PREVIEW = "FEEDBACK_ROADMAP_LOCAL_PREVIEW"
_PREVIEW_KEY_HEADER = "X-Portfolio-Preview-Key"


def register_feedback_roadmap_routes(app):
    app.add_url_rule("/feedback-to-roadmap", view_func=feedback_roadmap)
    app.add_url_rule(
        "/feedback-to-roadmap/evaluate", view_func=evaluate_feedback_roadmap, methods=["POST"],
    )


def _is_local_preview():
    if current_app.config.get(_LOCAL_PREVIEW) is not True:
        return False
    try:
        hostname = urlsplit(request.host_url).hostname
        return hostname in {"127.0.0.1", "localhost", "::1"} and ip_address(request.remote_addr).is_loopback
    except ValueError:
        return False


def feedback_roadmap():
    example, recorded = recorded_sample()
    response = make_response(render_template(
        "feedback_roadmap.html",
        model=MODEL,
        example=example,
        themes=THEMES,
        sources=SOURCES,
        recorded=recorded,
        allow_preview_key=_is_local_preview(),
        keychain_url=None,
        evaluation_url=url_for("evaluate_feedback_roadmap"),
    ))
    response.headers["Cache-Control"] = "no-store"
    return response


def _evaluation_response(data, status=200):
    response = jsonify(data)
    response.status_code = status
    response.headers["Cache-Control"] = "no-store"
    return response


def evaluate_feedback_roadmap():
    if not _is_local_preview():
        return _evaluation_response({"error": "Live model evaluation is only available in the local preview."}, 404)
    if request.headers.get("Origin") != request.host_url.rstrip("/"):
        return _evaluation_response({"error": "Open the local preview to run the decision model."}, 403)
    if not request.is_json:
        return _evaluation_response({"error": "Submit a JSON evaluation request."}, 415)
    if request.content_length is None or request.content_length > _MAX_BODY_BYTES:
        return _evaluation_response({"error": "The feedback batch is missing or too large."}, 413)

    try:
        payload = request.get_json(silent=True)
    except RecursionError:
        return _evaluation_response({"error": "The feedback batch must be a valid JSON object."}, 400)

    api_key = (
        request.headers.get(_PREVIEW_KEY_HEADER)
        or os.environ.get("FEEDBACK_ROADMAP_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
    )
    try:
        return _evaluation_response(evaluate_feedback(payload, api_key))
    except DecisionServiceError as error:
        return _evaluation_response({"error": str(error)}, error.status)
