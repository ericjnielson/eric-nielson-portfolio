"""Streaming endpoint shared by the portfolio's Flask entry points."""

import json
import os
from collections import deque
from threading import Lock
from time import monotonic

from flask import Response, request

from diffusion_model import generate as generate_answer


PAGES_ORIGIN = "https://ericjnielson.github.io"
MAX_SECONDS = 90
MAX_STARTS_PER_MINUTE = 12


def register_diffusion_routes(app, *, generate=generate_answer, execute=None):
    # One active model run per process. The deployment starts one process per instance.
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
        if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 240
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
                events = iter(generate(prompt.strip(), size))
                while True:
                    if monotonic() - start > MAX_SECONDS:
                        yield b'{"type":"error","code":"timeout"}\n'
                        return
                    event = execute(next, events, None) if execute else next(events, None)
                    if event is None:
                        return
                    yield (json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n").encode()
            except Exception as exc:
                app.logger.error("Diffusion run failed (%s)", type(exc).__name__)
                yield b'{"type":"error","code":"unavailable"}\n'

        response = Response(stream(), mimetype="application/x-ndjson", headers=headers)
        # WSGI calls close even if the client leaves before reading the first frame.
        response.call_on_close(slot.release)
        return response
