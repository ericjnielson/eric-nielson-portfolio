"""Streaming endpoint shared by the portfolio's Flask entry points."""

import json
import os
from collections import deque
from contextlib import ExitStack, closing
from threading import Lock
from time import monotonic

from flask import Response, request

from autoregressive_model import generate as generate_autoregressive
from diffusion_model import generate as generate_answer


PAGES_ORIGIN = "https://ericjnielson.github.io"
MAX_SECONDS = 90
MAX_STARTS_PER_MINUTE = 12


def _model_events(prompt, size, models, execute, start):
    """Advance each unfinished model once per pass. No model runs ahead."""
    def advance(events, expected):
        if monotonic() - start > MAX_SECONDS:
            return {"type": "error", "code": "timeout"}
        event = execute(next, events, None) if execute else next(events, None)
        if event is None or event.get("type") not in (expected, "error"):
            raise RuntimeError("Incomplete generation stream")
        return event

    with ExitStack() as cleanup:
        active = {}
        ready = {"type": "ready"}
        for key, model in models.items():
            events = iter(model(prompt, size))
            if hasattr(events, "close"):
                cleanup.callback(events.close)
            event = advance(events, "ready")
            if event["type"] == "error":
                yield event
                return
            ready["offset" if key == "frame" else "autoregressiveOffset"] = event["offset"]
            active[key] = events
        yield ready

        while active:
            # A completed side remains null while the other model keeps generating.
            message = {"type": "frame", **dict.fromkeys(models)}
            for key in tuple(active):
                event = advance(active[key], "frame")
                if event["type"] == "error":
                    yield event
                    return
                message[key] = event["frame"]
                if "answer" in message[key]:
                    del active[key]
            yield message


def register_diffusion_routes(app, *, generate=generate_answer,
                              autoregressive=generate_autoregressive, execute=None):
    # One active request per process, including requests that run both models.
    slot = Lock()
    starts = deque()

    @app.route("/diffusion-lab/generate", methods=["POST", "OPTIONS"])
    def diffusion_generate():
        origin = request.headers.get("Origin")
        scheme = "https" if os.environ.get("K_SERVICE") else request.scheme
        if origin not in (None, f"{scheme}://{request.host}", PAGES_ORIGIN):
            return {"code": "forbidden"}, 403
        headers = {"Cache-Control": "no-store, no-transform", "Vary": "Origin"}
        if origin == PAGES_ORIGIN:
            headers.update({
                "Access-Control-Allow-Origin": PAGES_ORIGIN,
                "Access-Control-Allow-Methods": "POST",
                "Access-Control-Allow-Headers": "Content-Type",
            })
        if request.method == "OPTIONS":
            return "", 204, headers
        if request.mimetype != "application/json":
            return {"code": "use_json"}, 415, headers
        if (request.content_length or 0) > 4096:
            return {"code": "too_large"}, 413, headers
        raw = request.stream.read(4097)
        if len(raw) > 4096:
            return {"code": "too_large"}, 413, headers
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict):
            return {"code": "invalid_input"}, 400, headers
        prompt, size = data.get("prompt"), data.get("size")
        mode = data.get("mode", "diffusion")
        if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 240
                or mode not in ("diffusion", "compare")
                or type(size) is not int or size not in (16, 32, 64)):
            return {"code": "invalid_input"}, 400, headers

        if not slot.acquire(blocking=False):
            return {"code": "busy"}, 429, {**headers, "Retry-After": "5"}
        start = monotonic()
        while starts and start - starts[0] >= 60:
            starts.popleft()
        if len(starts) >= MAX_STARTS_PER_MINUTE:
            slot.release()
            return {"code": "rate_limit"}, 429, {**headers, "Retry-After": "60"}
        starts.append(start)

        def stream():
            # No request context is needed once Flask returns the response. Never log prompts.
            yield b'{"type":"starting"}\n'
            try:
                models = {"frame": generate}
                if mode == "compare":
                    models["autoregressive"] = autoregressive
                with closing(_model_events(prompt.strip(), size, models, execute, start)) as events:
                    for event in events:
                        yield (json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n").encode()
            except Exception as exc:
                app.logger.error("Diffusion run failed (%s)", type(exc).__name__)
                yield b'{"type":"error","code":"unavailable"}\n'

        response = Response(stream(), mimetype="application/x-ndjson", headers=headers)
        # WSGI calls close even if the client leaves before reading the first frame.
        response.call_on_close(slot.release)
        return response
