"""Bonga — self-test for the web interface. No models, no microphone.

scripts\\selftest.py checks the logic around the models; this checks the
layer around the logic — the HTTP routes, the WebSocket conversation, and
the clip player added so the interface can be demonstrated without a
microphone and without the presenter speaking the language being shown.

A stand-in pipeline stands where Whisper and NLLB would be. That is the
point: recognition quality already has five scripts measuring it, and
loading a 600M translator to prove that a socket delivers a message would
turn a two-second test into a two-minute one.

    python scripts\\selftest_web.py

What it proves:
  * the page is served and the clip catalogue is readable
  * a clip id from a browser cannot address a file outside the testsets
  * one Play produces loading -> working -> transcript -> result -> done
  * the result the page receives carries the spans, so a code-switched
    turn can be displayed as one
  * five clips in a row load the models once, and a settings change
    reloads them instead of demonstrating the previous settings
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

PASSED = 0
FAILED = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [ok]   {label}")
    else:
        FAILED += 1
        print(f"  [FAIL] {label}" + (f"  —  {detail}" if detail else ""))


class StandInPipeline:
    """Answers like the real one, loads nothing.

    Returns a code-switched Spanish/English turn with real spans, because
    the span display is the part of the page that had never once been
    exercised.
    """

    builds = 0

    def __init__(self, config=None):
        StandInPipeline.builds += 1
        self.config = config

    def warmup(self, *args, **kwargs):
        pass

    def close(self):
        pass

    def process(self, audio, output_lang=None, source_lang=None,
                on_transcript=None):
        from bonga.asr.base import Segment, Transcript
        from bonga.lid import Span
        from bonga.pipeline import OutputPiece, PipelineResult

        seconds = len(audio) / 16_000.0
        spoken = "necesito ir al hospital but I have no insurance"
        if on_transcript is not None:
            on_transcript(spoken, "es")

        transcript = Transcript(
            spoken, "es", 0.88,
            [Segment(0.0, seconds, spoken, avg_logprob=-0.31)],
            seconds, 0.4, "stand-in")

        return PipelineResult(
            transcript=transcript,
            output_text="I need to go to the hospital but I have no insurance",
            output_lang=output_lang or "en",
            pieces=[OutputPiece("necesito ir al hospital", "es", True),
                    OutputPiece("but I have no insurance", "en", False)],
            spans=[Span("es", "necesito ir al hospital"),
                   Span("en", "but I have no insurance")],
            audio_seconds=seconds, transcribe_latency=0.4,
            translate_latency=0.6, total_latency=1.0,
            notes=[])


def get(port: int, path: str):
    """status and body — read inside the `with`, or the stream is closed.

    The body is decoded leniently because one of these routes serves a
    wav file, and a test helper that chokes on audio would be a silly
    thing to debug.
    """
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}",
                                timeout=10) as response:
        return response.status, response.read().decode("utf-8", "replace")


async def drain_until(socket, kind: str, timeout: float = 30.0):
    """Collect events until `kind` arrives. Returns every event seen."""
    seen = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = json.loads(
            await asyncio.wait_for(socket.recv(), max(deadline - time.time(), 1)))
        seen.append(message)
        if message.get("type") == kind:
            return seen
    raise AssertionError(f"no {kind} event within {timeout}s: "
                         + ", ".join(m.get('type', '?') for m in seen))


async def run(port: int, web_app=None) -> None:
    import websockets

    import bonga.web.server as web

    print("\nroutes")
    status, page = get(port, "/")
    check("the page is served", status == 200 and "<title>Bonga" in page)
    catalogue = json.loads(get(port, "/api/clips")[1])["clips"]
    check("the clip catalogue is readable", bool(catalogue),
          f"{len(catalogue)} clips")
    languages = json.loads(get(port, "/api/languages")[1])
    check("the language list carries the settings",
          "settings" in languages and "model" in languages)

    clip = next(c for c in catalogue if c["lang"])
    clip_path_on_disk = web.clip_path(clip["id"])
    print(f"\nplaying {clip['id']} ({clip['lang']})")

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as socket:
        hello = json.loads(await asyncio.wait_for(socket.recv(), 10))
        check("the socket greets with the current settings",
              hello.get("type") == "hello" and "settings" in hello)
        check("the greeting did not fail silently", not hello.get("error"),
              str(hello.get("error")))

        await socket.send(json.dumps({"action": "play",
                                      "clip": "../../etc/passwd"}))
        seen = await drain_until(socket, "clip_done", 15)
        check("a hostile clip id is refused, not played",
              any(m["type"] == "warning" for m in seen)
              and not any(m["type"] == "result" for m in seen))

        await socket.send(json.dumps({"action": "play", "clip": clip["id"]}))
        seen = await drain_until(socket, "clip_done")
        order = [m["type"] + (f"/{m.get('state')}" if m["type"] == "status"
                              else "") for m in seen]
        # The two `preview` events bracket the live-caption replay; the
        # page starts and stops the audio on them, so their position in
        # the sequence is part of the contract.
        check("one Play runs the whole sequence",
              order == ["status/loading", "status/working", "preview",
                        "transcript", "result", "preview", "clip_done"],
              " -> ".join(order))
        previews = [m for m in seen if m["type"] == "preview"]
        check("the audio is told when to start and stop",
              [m.get("state") for m in previews] == ["start", "stop"],
              str(previews))
        check("the start arrives before any transcript",
              order.index("preview") < order.index("transcript"))

        result = next(m for m in seen if m["type"] == "result")
        check("the page is told the turn was code-switched",
              result["code_switched"] is True)
        check("both languages reach the page",
              {l["code"] for l in result["languages"]} == {"es", "en"},
              str(result["languages"]))
        check("the spans reach the page with their languages",
              [(p["lang"], p["translated"]) for p in result["pieces"]]
              == [("es", True), ("en", False)])
        check("the timings are numbers the page can print",
              all(isinstance(v, (int, float))
                  for v in result["timings"].values()))

        built = StandInPipeline.builds
        for _ in range(4):
            await socket.send(json.dumps({"action": "play",
                                          "clip": clip["id"]}))
            await drain_until(socket, "clip_done")
        check("five clips in a row load the models once",
              StandInPipeline.builds == built,
              f"{StandInPipeline.builds - built} extra loads")

        await socket.send(json.dumps({"action": "settings",
                                      "settings": {"output_lang": "fr"}}))
        await asyncio.wait_for(socket.recv(), 10)
        await socket.send(json.dumps({"action": "play", "clip": clip["id"]}))
        seen = await drain_until(socket, "clip_done")
        result = next(m for m in seen if m["type"] == "result")
        check("a settings change takes effect on the next clip",
              result["output_lang"] == "fr", result["output_lang"])
        check("and reloads rather than reusing the old configuration",
              StandInPipeline.builds == built + 1,
              f"{StandInPipeline.builds} builds")

        # Uploading audio from the page. The browser's filename is a
        # hint, never a path.
        print("\nuploading")
        import urllib.error

        def post(body, filename):
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/clip", data=body,
                headers={"x-filename": filename}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as exc:
                return exc.code, json.load(exc)

        with open(clip_path_on_disk, "rb") as fh:
            audio = fh.read()
        status, body = post(audio, "My Recording (2).wav")
        check("an audio file uploads and becomes playable",
              status == 200 and body.get("id", "").startswith("upload/"),
              str(body))
        uploaded = body.get("id")
        check("a path in the filename cannot escape the upload folder",
              post(audio, "../../../evil.wav")[1].get("id")
              == "upload/evil.wav")
        check("a non-audio extension is refused", post(audio, "x.txt")[0] == 415)
        check("an empty body is refused", post(b"", "x.wav")[0] == 400)
        check("an oversized file is refused",
              post(b"0" * (26 * 1024 * 1024), "big.wav")[0] == 413)
        for hostile in ("upload/../../etc/passwd", "upload/..",
                        "upload/missing.wav"):
            check(f"the clip id {hostile!r} resolves to nothing",
                  web.clip_path(hostile) is None)

        await socket.send(json.dumps({"action": "play", "clip": uploaded}))
        seen = await drain_until(socket, "clip_done")
        check("the uploaded file runs through the same pipeline",
              any(m["type"] == "result" for m in seen),
              ", ".join(m["type"] for m in seen))

        # The demo depends on this: Start and Play must not sit silent
        # while 3GB of models load in front of an audience.
        print("\nwarming up ahead of time")
        await socket.send(json.dumps({"action": "warm"}))
        seen = await drain_until(socket, "warm", 30)
        states = [m.get("state") for m in seen if m["type"] == "warm"]
        check("asking to warm up reports that it started",
              states and states[0] == "loading", str(states))
        seen = await drain_until(socket, "warm", 30)
        ready = [m for m in seen if m["type"] == "warm"]
        check("and reports when it is ready, with how long it took",
              ready and ready[-1].get("state") == "ready"
              and isinstance(ready[-1].get("seconds"), (int, float)),
              str(ready))
        check("the manager knows it is warm",
              web_app.state.manager.warm is True)

        print("\nserving the audio")
        status, _ = get(port, f"/api/audio?clip={clip['id']}")
        check("the page can fetch the clip it is transcribing", status == 200)
        for hostile in ("../bonga/config.py", "testset/../x.wav", "",
                        "models/registry.json"):
            try:
                get(port, "/api/audio?clip="
                    + urllib.parse.quote(hostile, safe=""))
                check(f"audio for {hostile!r} is refused", False)
            except urllib.error.HTTPError as exc:
                check(f"audio for {hostile!r} is refused", exc.code == 404)

        # A broken preview model must cost the preview, not the turn.
        print("\nthe live preview is optional")
        saved = web.SessionManager._stream_preview

        def explode(self, audio, settings):
            raise RuntimeError("no such model")

        web.SessionManager._stream_preview = explode
        try:
            await socket.send(json.dumps({"action": "play",
                                          "clip": clip["id"]}))
            seen = await drain_until(socket, "clip_done")
            check("a failing live preview does not lose the result",
                  any(m["type"] == "result" for m in seen),
                  ", ".join(m["type"] for m in seen))
            check("and the page is told why the preview is missing",
                  any(m["type"] == "warning" and "preview" in m.get("text", "")
                      for m in seen))
        finally:
            web.SessionManager._stream_preview = saved

        await socket.send(json.dumps({"action": "nonsense"}))
        await socket.send(json.dumps({"action": "settings",
                                      "settings": {"injected": True}}))
        ack = json.loads(await asyncio.wait_for(socket.recv(), 10))
        check("an unknown action is ignored, not fatal",
              ack.get("type") == "settings")
        check("an unknown setting is dropped, not stored",
              "injected" not in ack["settings"])


def main() -> int:
    print()
    print("=" * 60)
    print("  BONGA — web interface self-test (no models, no mic)")
    print("=" * 60)

    try:
        import uvicorn                       # noqa: F401
        import websockets                    # noqa: F401
    except ImportError as exc:
        print(f"\n  needs the web dependencies: {exc}")
        print('    pip install fastapi "uvicorn[standard]"\n')
        return 2

    import uvicorn

    import bonga.web.server as web

    web.BongaPipeline = StandInPipeline      # the whole trick

    try:
        app = web.create_app()
    except RuntimeError as exc:
        print(f"\n  {exc}\n")
        return 2

    port = 8771
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):                      # wait for the port, briefly
        time.sleep(0.1)
        if server.started:
            break
    else:
        print("\n  the server did not start\n")
        return 1

    try:
        asyncio.run(run(port, app))
    except AssertionError as exc:
        global FAILED
        FAILED += 1
        print(f"  [FAIL] {exc}")

    print()
    print("=" * 60)
    print(f"  {PASSED} passed, {FAILED} failed")
    print("=" * 60)
    print()
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
