"""Streaming endpoint shared by the portfolio's Flask entry points."""

import json
import os
from collections import deque
from contextlib import ExitStack, closing
from itertools import chain
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic

from flask import Response, request

from autoregressive_model import generate as generate_autoregressive, load_model as load_autoregressive
from diffusion_model import generate as generate_answer, load_model as load_diffusion


PAGES_ORIGIN = "https://ericjnielson.github.io"
MAX_SECONDS = 90
MAX_STARTS_PER_MINUTE = 12
WARMUP_RETRY_SECONDS = 30


def _preload_models():
    """Populate the same cached CPU sessions used by the two generators."""
    load_diffusion()
    load_autoregressive()


def _advance(events, expected, deadline, origin):
    if monotonic() > deadline:
        return {"type": "error", "code": "timeout"}
    event = next(events, None)
    if event is None or event.get("type") not in (expected, "error"):
        raise RuntimeError("Incomplete generation stream")
    if origin is not None and event["type"] == "frame":
        # Measure inside the inference thread, before queuing or serializing.
        finished = monotonic()
        if finished > deadline:
            return {"type": "error", "code": "timeout"}
        elapsed = round((finished - origin) * 1000, 3)
        return {"type": "frame", "frame": {**event["frame"], "elapsedMs": elapsed}}
    return event


def _timed_frames(active, advance, deadline):
    # app.py patches threading and queue before importing this module. There,
    # these workers are green and advance offloads each pass to Eventlet's tpool.
    # Plain Flask and the recording script use ordinary threads.
    completed = Queue()
    begin, stop = Event(), Event()

    def run(key, events):
        begin.wait()
        try:
            while not stop.is_set():
                event = advance(events, "frame", origin)
                if event["type"] == "error":
                    stop.set()
                completed.put((key, event))
                if event["type"] == "error" or "answer" in event["frame"]:
                    return
        except Exception as exc:
            stop.set()
            completed.put((key, exc))

    workers = []
    try:
        for key, events in active.items():
            worker = Thread(target=run, args=(key, events))
            worker.start()
            workers.append(worker)
        origin = monotonic()
        begin.set()
        remaining = len(workers)
        while remaining:
            try:
                key, event = completed.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                yield {"type": "error", "code": "timeout"}
                return
            if isinstance(event, Exception):
                raise event
            if event["type"] == "error":
                yield event
                return
            frame = event["frame"]
            if "answer" in frame:
                remaining -= 1
            yield {"type": "frame", **dict.fromkeys(active), key: frame}
    finally:
        # An in-flight ONNX call cannot be interrupted. Keep the request slot
        # until it returns, then let the caller close the model iterators.
        stop.set()
        begin.set()
        for worker in workers:
            worker.join()


def timed_model_events(prompt, size, models, execute, start):
    """Prepare both models, then stream independent passes on one shared clock."""
    yield from _model_events(prompt, size, models, execute, start, timed=True)


def _model_events(prompt, size, models, execute, start, *, timed=False):
    deadline = start + MAX_SECONDS

    def advance(events, expected, origin=None):
        if execute:
            return execute(_advance, events, expected, deadline, origin)
        return _advance(events, expected, deadline, origin)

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

        if timed:
            yield from _timed_frames(active, advance, deadline)
            return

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
    # One active generation per process, including runs with both models.
    slot = Lock()
    starts = deque()
    # lru_cache can run the same loader twice on concurrent cache misses.
    # Guard initialization outside the native worker pool so Eventlet can yield.
    initializing = Lock()
    warmed = False
    retry_after = 0

    def warm_models(headers):
        nonlocal warmed, retry_after
        with initializing:
            if warmed:
                return {"ready": True}, 200, headers
            if monotonic() < retry_after:
                return {"ready": False}, 503, headers
            try:
                # Stay inside the warmup request so Cloud Run can allocate CPU
                # until both sessions are ready. Never generate a dummy answer.
                if execute:
                    execute(_preload_models)
                else:
                    _preload_models()
            except Exception as exc:
                app.logger.warning("Lab warmup failed (%s)", type(exc).__name__)
                retry_after = monotonic() + WARMUP_RETRY_SECONDS
                return {"ready": False}, 503, headers
            warmed = True
            return {"ready": True}, 200, headers

    @app.route("/diffusion-lab/warmup", methods=["POST", "OPTIONS"],
               endpoint="diffusion_warmup", defaults={"warmup": True})
    @app.route("/diffusion-lab/generate", methods=["POST", "OPTIONS"])
    def diffusion_generate(warmup=False):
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
        if warmup:
            if data:
                return {"code": "invalid_input"}, 400, headers
            return warm_models(headers)
        prompt, size = data.get("prompt"), data.get("size")
        mode = data.get("mode", "diffusion")
        timed = data.get("timed", False)
        if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 240
                or mode not in ("diffusion", "compare")
                or type(timed) is not bool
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
            nonlocal warmed
            # No request context is needed once Flask returns the response. Never log prompts.
            yield b'{"type":"starting"}\n'
            try:
                models = {"frame": generate}
                if mode == "compare":
                    models["autoregressive"] = autoregressive
                generate_events = timed_model_events if timed else _model_events
                with closing(generate_events(prompt.strip(), size, models, execute, start)) as events:
                    # The first event prepares the sessions and tokenizers.
                    # Release the lock before yielding or doing any inference.
                    with initializing:
                        ready = next(events)
                        if mode == "compare" and ready["type"] == "ready":
                            warmed = True
                    for event in chain((ready,), events):
                        yield (json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n").encode()
            except Exception as exc:
                app.logger.error("Diffusion run failed (%s)", type(exc).__name__)
                yield b'{"type":"error","code":"unavailable"}\n'

        response = Response(stream(), mimetype="application/x-ndjson", headers=headers)
        # WSGI calls close even if the client leaves before reading the first frame.
        response.call_on_close(slot.release)
        return response
