"""Bonga's web interface — a local server, the browser as the screen.

The microphone stays on the server side. Streaming raw audio out of a
browser and back would add a network hop, a codec, and a resampling step to
a pipeline whose entire budget is a few seconds — and Bonga already runs on
the same machine as the browser. So the page is a display and a control
panel, not an audio source.

What the page gets over the WebSocket:

    status      listening / hearing you / working
    utterance   how much speech was captured, and whether parts were joined
    result      the transcript as spoken, and the text in the chosen language
    stats       whether the machine is keeping up

What it sends back:

    start / stop
    output language
    the advanced settings, which live in their own panel because a
    conversation screen should be about the conversation
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import tempfile
import threading
import time
from typing import Optional

# FastAPI must be imported at MODULE level, not inside create_app().
#
# This file uses `from __future__ import annotations`, which turns every
# annotation into a string. FastAPI then resolves "WebSocket" by looking it
# up in this module's globals — so a function-local import leaves it
# unresolvable, and the route silently fails to register properly. The
# symptom is a WebSocket that accepts and then closes instantly with no
# error anywhere, which is about as unhelpful as failures get.
try:
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    FASTAPI_ERROR = None
except ImportError as exc:      # the web UI is optional
    FastAPI = Request = WebSocket = WebSocketDisconnect = None
    FileResponse = JSONResponse = None
    FASTAPI_ERROR = exc

from bonga.config import LANGUAGES, ORIGINAL, ASRConfig, AudioConfig, BongaConfig, MTConfig
from bonga.pipeline import BongaPipeline
from bonga.registry import load_registry, model_for_session, tier
from bonga.stream import StreamEvent, StreamingSession

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "static", "index.html")
PROJECT = os.path.dirname(os.path.dirname(HERE))

# Folders of recorded clips. The page can play one through the pipeline
# instead of listening to a microphone, which is what makes the interface
# demonstrable: the clips are the same ones every measurement in this
# project is run on, so what the page shows is what the numbers describe,
# and a demo of code-switched Spanish does not depend on the presenter
# speaking Spanish.
CLIP_FOLDERS = "testset*"

# Audio the listener drops on the page. Kept outside the project, because
# someone else's recording is not part of this repository and should not
# quietly become part of it.
UPLOADS = os.path.join(tempfile.gettempdir(), "bonga-web-uploads")
MAX_UPLOAD = 25 * 1024 * 1024


def result_payload(result) -> dict:
    """The shape the page expects for one finished turn.

    Shared by the live session and the clip player on purpose: a demo that
    travels down its own display path proves nothing about the thing being
    demonstrated.
    """
    return {
        "spoken": result.transcript.text,
        "output": result.output_text,
        "output_lang": result.output_lang,
        "code_switched": result.is_code_switched,
        "languages": [
            {"code": code,
             "name": LANGUAGES[code].name if code in LANGUAGES else code,
             "chars": chars}
            for code, chars in result.languages_heard
        ],
        "pieces": [
            {"text": piece.text, "lang": piece.source_lang,
             "translated": piece.translated}
            for piece in result.pieces
        ],
        "timings": {
            "audio": round(result.audio_seconds, 2),
            "transcribe": round(result.transcribe_latency, 2),
            "translate": round(result.translate_latency, 2),
            "total": round(result.total_latency, 2),
            "realtime": round(result.realtime_factor, 2),
        },
        "notes": result.notes,
    }


def clip_catalogue() -> list:
    """Every recorded clip under the project's testset folders.

    The reference language and register come along where a references.json
    knows them, so the picker can say what a clip is rather than only what
    it is called.
    """
    catalogue = []
    for folder in sorted(glob.glob(os.path.join(PROJECT, CLIP_FOLDERS))):
        if not os.path.isdir(folder):
            continue
        references = {}
        ref_path = os.path.join(folder, "references.json")
        if os.path.exists(ref_path):
            try:
                with open(ref_path, "r", encoding="utf-8") as fh:
                    references = json.load(fh)
            except Exception:
                references = {}      # a corrupt file must not hide the clips
        for path in sorted(glob.glob(os.path.join(folder, "*.wav"))):
            name = os.path.basename(path)
            entry = references.get(name)
            if not isinstance(entry, dict):
                entry = {}
            catalogue.append({
                "id": f"{os.path.basename(folder)}/{name}",
                "folder": os.path.basename(folder),
                "name": name,
                "lang": entry.get("lang") or "",
                "kind": entry.get("kind") or "",
            })
    return catalogue


def clip_path(clip_id: str):
    """A catalogue id back to a path on disk, or None.

    The id arrives over a socket, so it is treated as untrusted input: only
    a "<testset folder>/<name>.wav" pair that really exists under the
    project folder resolves. An absolute path, a "..", or a backslash
    resolves to None rather than to somewhere on the filesystem.
    """
    parts = (clip_id or "").replace("\\", "/").split("/")
    if len(parts) != 2:
        return None
    folder, name = parts
    if folder == "upload":
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            return None
        root = os.path.abspath(UPLOADS)
        path = os.path.abspath(os.path.join(root, name))
        if os.path.commonpath([root, path]) != root:
            return None
        return path if os.path.isfile(path) else None
    if not re.fullmatch(r"testset[A-Za-z0-9_.-]*", folder):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(wav|mp3|m4a|flac|ogg)", name):
        return None
    root = os.path.abspath(PROJECT)
    path = os.path.abspath(os.path.join(root, folder, name))
    if os.path.commonpath([root, path]) != root:
        return None
    return path if os.path.isfile(path) else None


class SessionManager:
    """Owns the single listening session and the pipeline behind it.

    One at a time, deliberately: a second concurrent Whisper decode on a
    CPU makes both slower, and two browser tabs fighting over one
    microphone is not a feature.
    """

    def __init__(self):
        self.session: Optional[StreamingSession] = None
        self.pipeline: Optional[BongaPipeline] = None
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.clients = set()
        self.settings = {
            "output_lang": "en",
            "expect": ["sw", "en"],
            "asr_model": None,
            "mt": "nllb",
            "silence_ms": 500,
            "batch_seconds": 2.0,
            "sensitivity": 3.5,
            "device": None,
            "beam": 1,
            "hotwords": "",
            "partials": True,
            "partial_model": "tiny",
            "partial_every": 1.0,
            "patience": 0.6,
            "routing": True,
        }
        # Clip playback keeps its own pipeline so pressing Play on five
        # clips in a row loads the models once.
        self.clip_pipeline: Optional[BongaPipeline] = None
        self.clip_key = None
        self.clip_thread: Optional[threading.Thread] = None
        self.preview_asr = None
        self.preview_name = None
        self.warm_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # --- talking to the page ---------------------------------------------

    def broadcast(self, payload: dict) -> None:
        """Push to every open tab, from whichever thread produced it."""
        if self.loop is None:
            return
        message = json.dumps(payload)
        for websocket in list(self.clients):
            asyncio.run_coroutine_threadsafe(
                self._send(websocket, message), self.loop)

    @staticmethod
    async def _send(websocket, message: str) -> None:
        try:
            await websocket.send_text(message)
        except Exception:
            pass

    # --- lifecycle --------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def resolved_model(self) -> str:
        """The actual model name handed to the recogniser.

        Kept separate from model_label(): the label is prose for the
        settings panel, and passing prose where a model path belongs would
        fail at load time with a confusing error.
        """
        if self.settings["asr_model"]:
            return self.settings["asr_model"]
        if self.settings.get("routing", True):
            # The router loads its own models; this is just its first pass.
            return "small"
        return model_for_session(self.settings["expect"], "small")

    def model_label(self) -> str:
        """What to show a human in the settings panel."""
        if self.settings["asr_model"]:
            return self.settings["asr_model"]
        if self.settings.get("routing", True):
            entries = load_registry()
            # A registry entry whose model IS the first-pass model is a
            # measurement, not a specialist. Including it produced the
            # label "small, then small per sentence".
            tuned = sorted({entries[c].model for c in self.settings["expect"]
                            if c in entries and entries[c].model != "small"})
            if tuned:
                return f"small, then {', '.join(tuned)} per sentence"
            return "small — no tuned model for these languages"
        return model_for_session(self.settings["expect"], "small")

    @property
    def clip_running(self) -> bool:
        return self.clip_thread is not None and self.clip_thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.running:
                return
            if self.clip_running:
                self.broadcast({"type": "warning",
                                "text": "a clip is still playing"})
                return

            # Two Whisper models and two translators in memory at once is
            # how a 16GB laptop runs out during a demo. The clip pipeline
            # is rebuilt on the next Play.
            if self.clip_pipeline is not None:
                try:
                    self.clip_pipeline.close()
                except Exception:
                    pass
                self.clip_pipeline, self.clip_key = None, None

            settings = dict(self.settings)
            model = self.resolved_model()

            self.broadcast({"type": "status", "state": "loading",
                            "text": f"loading {self.model_label()}"})

            audio_cfg = AudioConfig(device=settings["device"])
            config = BongaConfig(
                audio=audio_cfg,
                asr=ASRConfig(
                    model_size=model,
                    beam_size=int(settings["beam"]),
                    hotwords=(settings["hotwords"] or "").strip() or None,
                ),
                mt=MTConfig(backend=settings["mt"]),
                output_lang=settings["output_lang"],
                expected_langs=tuple(settings["expect"]),
                route_by_language=bool(settings.get("routing", True)),
            )

            def run() -> None:
                from bonga.audio.vad import VADConfig

                try:
                    self.pipeline = BongaPipeline(config=config)
                    self.pipeline.warmup(settings["output_lang"])
                except Exception as exc:
                    self.broadcast({
                        "type": "status", "state": "error",
                        "text": f"{type(exc).__name__}: {exc}"})
                    return

                self.session = StreamingSession(
                    pipeline=self.pipeline,
                    output_lang=settings["output_lang"],
                    audio_config=audio_cfg,
                    vad_config=VADConfig(
                        end_ms=int(settings["silence_ms"]),
                        energy_ratio=float(settings["sensitivity"]),
                    ),
                    on_event=self._on_event,
                    min_dispatch_seconds=float(settings["batch_seconds"]),
                    coalesce_gap=float(settings.get("patience", 1.6)),
                    partial_model=(settings["partial_model"]
                                   if settings["partials"] else None),
                    partial_every=float(settings.get("partial_every", 1.0)),
                )
                try:
                    stats = self.session.run()
                    self.broadcast({
                        "type": "stopped",
                        "stats": {
                            "utterances": stats.utterances,
                            "processed": stats.processed,
                            "dropped": stats.dropped,
                            "audio": round(stats.total_audio, 1),
                            "processing": round(stats.total_processing, 1),
                            "realtime": round(stats.realtime_factor, 2),
                        }})
                except Exception as exc:
                    self.broadcast({"type": "status", "state": "error",
                                    "text": str(exc)})
                finally:
                    if self.pipeline:
                        self.pipeline.close()

            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        if self.session is not None:
            self.session.stop()

    # --- playing a recorded clip ------------------------------------------

    def _clip_pipeline_for(self, settings: dict):
        """A pipeline for clip playback, reused while the settings hold.

        Keyed on the settings that decide what gets loaded, so a settings
        change drops the old pipeline instead of quietly demonstrating the
        previous configuration.
        """
        key = (self.resolved_model(), settings["output_lang"],
               tuple(settings["expect"]), settings["mt"],
               int(settings["beam"]), (settings["hotwords"] or "").strip(),
               bool(settings.get("routing", True)))
        if self.clip_pipeline is not None and key == self.clip_key:
            return self.clip_pipeline
        if self.clip_pipeline is not None:
            try:
                self.clip_pipeline.close()
            except Exception:
                pass
            self.clip_pipeline, self.clip_key = None, None

        config = BongaConfig(
            audio=AudioConfig(device=settings["device"]),
            asr=ASRConfig(
                model_size=self.resolved_model(),
                beam_size=int(settings["beam"]),
                hotwords=(settings["hotwords"] or "").strip() or None,
            ),
            mt=MTConfig(backend=settings["mt"]),
            output_lang=settings["output_lang"],
            expected_langs=tuple(settings["expect"]),
            route_by_language=bool(settings.get("routing", True)),
        )
        pipeline = BongaPipeline(config=config)
        pipeline.warmup(settings["output_lang"])
        self.clip_pipeline, self.clip_key = pipeline, key
        return pipeline

    def _stream_preview(self, audio, settings) -> None:
        """Replay a recorded clip as if it were being spoken now.

        The live path shows captions by re-decoding a growing buffer with
        a small model and committing what two decodes agree on. A clip
        arrives all at once, so none of that happens and the one feature
        people most want to see is the one a file demo cannot show.

        This walks the clip forward in real time and runs exactly the
        same agreement over exactly the same kind of hypotheses, so what
        you watch is the behaviour, not an animation of it.
        """
        from bonga.agreement import LocalAgreement
        from bonga.asr.whisper_local import FasterWhisperASR
        from bonga.config import ASRConfig

        rate = AudioConfig().sample_rate
        step = max(float(settings.get("partial_every", 1.0)), 0.4)
        total = len(audio) / float(rate)
        if total < step * 1.5:
            return                      # too short to stream anything

        if self.preview_asr is None or self.preview_name != settings["partial_model"]:
            self.preview_asr = FasterWhisperASR(ASRConfig(
                model_size=settings["partial_model"], beam_size=1,
                temperature_fallback=False))
            self.preview_name = settings["partial_model"]

        agreement = LocalAgreement()
        # The page starts the audio when it sees this, so the sound and
        # the captions begin together rather than the audio starting
        # while the first model is still loading.
        self.broadcast({"type": "preview", "state": "start"})
        clock = time.perf_counter()
        at = step
        while at < total:
            # Keep to the clip's own timeline: if the decode took longer
            # than the step, skip ahead rather than falling behind, which
            # is what the live path does when the CPU cannot keep up.
            behind = (time.perf_counter() - clock) - at
            if behind < 0:
                time.sleep(-behind)
            began = time.perf_counter()
            try:
                transcript = self.preview_asr.transcribe(
                    audio[:int(at * rate)])
            except Exception:
                return                  # a preview is never worth an error
            cost = time.perf_counter() - began
            if transcript.text.strip():
                agreement.feed(transcript.text)
                self.broadcast({
                    "type": "partial",
                    "text": agreement.text,
                    "settled": agreement.committed,
                    "tentative": agreement.tentative,
                    "raw": transcript.text,
                    "seconds": round(at, 1),
                    "decode_ms": int(cost * 1000),
                })
            at += step
            if time.perf_counter() - clock > total + 10:
                return                  # the machine cannot keep up; stop

    @property
    def warm(self) -> bool:
        return self.clip_pipeline is not None or self.running

    def warm_up(self) -> None:
        """Load the models now, so Start and Play are instant later.

        Loading happens on first use otherwise, which on this machine is
        the better part of a minute: whisper-small, a second recogniser
        for live captions, and a 2.5GB translator. That is survivable
        alone at a desk and not survivable in front of an audience, so
        the page can ask for it in advance.
        """
        with self._lock:
            if self.running or self.clip_running or self.warm_thread_alive:
                return
            settings = dict(self.settings)

            def run() -> None:
                began = time.perf_counter()
                self.broadcast({"type": "warm", "state": "loading",
                                "text": f"loading {self.model_label()}"})
                try:
                    self._clip_pipeline_for(settings)
                except Exception as exc:
                    self.broadcast({"type": "warm", "state": "failed",
                                    "text": f"{type(exc).__name__}: {exc}"})
                    return
                self.broadcast({
                    "type": "warm", "state": "ready",
                    "seconds": round(time.perf_counter() - began, 1)})

            self.warm_thread = threading.Thread(target=run, daemon=True)
            self.warm_thread.start()

    @property
    def warm_thread_alive(self) -> bool:
        return self.warm_thread is not None and self.warm_thread.is_alive()

    def play(self, clip_id: str) -> None:
        """Run one recorded clip through the pipeline, as if just spoken.

        Same pipeline, same events, same display as the microphone — only
        the source of the samples differs. That is the point: it makes the
        interface demonstrable on the exact audio the measurements use, and
        testable on a machine with no microphone at all.
        """
        path = clip_path(clip_id)
        if path is None:
            self.broadcast({"type": "warning",
                            "text": f"no such clip: {clip_id}"})
            self.broadcast({"type": "clip_done", "clip": clip_id})
            return

        with self._lock:
            if self.running:
                self.broadcast({
                    "type": "warning",
                    "text": "stop listening first — one CPU decode at a time"})
                self.broadcast({"type": "clip_done", "clip": clip_id})
                return
            if self.clip_running or self.warm_thread_alive:
                self.broadcast({"type": "warning",
                                "text": "still warming up \u2014 one moment"})
                self.broadcast({"type": "clip_done", "clip": clip_id})
                return
            settings = dict(self.settings)

            def run() -> None:
                from bonga.audio.capture import load_audio

                self.broadcast({"type": "status", "state": "loading",
                                "text": f"loading {self.model_label()}"})
                try:
                    pipeline = self._clip_pipeline_for(settings)
                    audio = load_audio(path)
                except Exception as exc:
                    self.broadcast({"type": "status", "state": "error",
                                    "text": f"{type(exc).__name__}: {exc}"})
                    self.broadcast({"type": "clip_done", "clip": clip_id})
                    return

                seconds = len(audio) / float(AudioConfig().sample_rate)
                self.broadcast({"type": "status", "state": "working",
                                "seconds": round(seconds, 1),
                                "pieces": 1, "backlog": 0})

                if settings.get("partials"):
                    try:
                        self._stream_preview(audio, settings)
                    except Exception as exc:
                        # The preview is a nicety. Losing the actual
                        # result to a missing small model would be
                        # absurd, and that is exactly what happened on
                        # a machine without the tiny weights cached.
                        self.broadcast({
                            "type": "warning",
                            "text": f"live preview unavailable "
                                    f"({type(exc).__name__}); the result "
                                    f"below is unaffected"})

                def heard(text, language=None):
                    self.broadcast({"type": "transcript", "text": text,
                                    "language": language or ""})

                try:
                    result = pipeline.process(
                        audio, output_lang=settings["output_lang"],
                        on_transcript=heard)
                    self.broadcast({"type": "result",
                                    **result_payload(result)})
                    self.broadcast({"type": "preview", "state": "stop"})
                except Exception as exc:
                    self.broadcast({"type": "status", "state": "error",
                                    "text": f"{type(exc).__name__}: {exc}"})
                finally:
                    self.broadcast({"type": "clip_done", "clip": clip_id})

            self.clip_thread = threading.Thread(target=run, daemon=True)
            self.clip_thread.start()

    # --- events from the listening session --------------------------------

    def _on_event(self, event: StreamEvent) -> None:
        if event.kind == "listening":
            self.broadcast({"type": "status", "state": "listening"})

        elif event.kind == "speech_start":
            self.broadcast({"type": "status", "state": "hearing"})

        elif event.kind == "utterance":
            self.broadcast({
                "type": "status", "state": "working",
                "seconds": round(event.utterance.seconds, 1),
                "pieces": event.meta.get("pieces", 1),
                "backlog": event.backlog,
            })

        elif event.kind == "partial":
            # A small model's read of a sentence still being spoken,
            # split into the prefix that has stopped changing and the
            # tail that has not. The page draws them differently; both
            # are replaced when the real transcript lands.
            self.broadcast({
                "type": "partial",
                "text": event.text,
                "settled": event.meta.get("settled", ""),
                "tentative": event.meta.get("tentative", event.text),
                # The newest hypothesis with no agreement applied. Every
                # word the model has heard, a tick earlier than the
                # settled text, at the cost of rewriting itself.
                "raw": event.meta.get("raw", event.text),
                "seconds": event.meta.get("seconds", 0),
                "decode_ms": event.meta.get("decode_ms", 0),
            })

        elif event.kind == "transcript":
            # The words are known; translation is still running. Showing
            # them now instead of waiting saves the speaker several seconds
            # of looking at an empty screen.
            self.broadcast({"type": "transcript", "text": event.text,
                            "language": event.meta.get("language", "")})

        elif event.kind == "result":
            self.broadcast({"type": "result",
                            **result_payload(event.result)})

        elif event.kind == "backlog":
            self.broadcast({"type": "warning", "text": event.text})

        elif event.kind == "error":
            self.broadcast({"type": "warning", "text": event.text})


def create_app():
    if FASTAPI_ERROR is not None:
        raise RuntimeError(
            "The web UI needs FastAPI, and uvicorn needs a WebSocket "
            "library:\n"
            '  pip install fastapi "uvicorn[standard]"'
        ) from FASTAPI_ERROR

    app = FastAPI(title="Bonga")
    manager = SessionManager()
    app.state.manager = manager

    @app.get("/")
    def index():
        return FileResponse(INDEX)

    @app.get("/api/languages")
    def languages():
        registry = load_registry()
        return JSONResponse({
            "languages": [
                {
                    "code": code,
                    "name": lang.name,
                    "native": lang.native_name,
                    "rtl": lang.rtl,
                    "tier": tier(code),
                    "registered": code in registry,
                }
                for code, lang in sorted(LANGUAGES.items(),
                                         key=lambda kv: kv[1].name)
            ],
            "original": ORIGINAL,
            "settings": manager.settings,
            "model": manager.model_label(),
        })

    @app.get("/api/clips")
    def clips():
        return JSONResponse({"clips": clip_catalogue()})

    @app.get("/api/audio")
    def audio(clip: str = ""):
        """The clip itself, so the page can play it while it transcribes.

        Watching a transcript appear with no sound tells you nothing
        about whether it is keeping up. The same guard as playback: a
        clip id that does not resolve to a real testset or uploaded file
        serves nothing.
        """
        path = clip_path(clip)
        if path is None:
            return JSONResponse({"error": "no such clip"}, status_code=404)
        return FileResponse(path)

    @app.post("/api/clip")
    async def upload(request: Request):
        """Accept one audio file from the page and make it playable.

        A raw body rather than a multipart form, so the UI needs no
        python-multipart and works on a machine with no network. The
        file is written outside the project, under a name this server
        chooses — the browser's filename is a hint, not a path.
        """
        data = await request.body()
        if not data:
            return JSONResponse({"error": "empty file"}, status_code=400)
        if len(data) > MAX_UPLOAD:
            return JSONResponse(
                {"error": f"{len(data) // 1048576}MB is over the "
                          f"{MAX_UPLOAD // 1048576}MB limit"},
                status_code=413)

        given = os.path.basename(request.headers.get("x-filename", "clip.wav"))
        extension = os.path.splitext(given)[1].lower()
        if extension not in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
            return JSONResponse(
                {"error": f"{extension or 'that'} is not an audio file this "
                          f"can read — wav, mp3, m4a, flac or ogg"},
                status_code=415)

        os.makedirs(UPLOADS, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_",
                      os.path.splitext(given)[0])[:60] or "clip"
        name = f"{stem}{extension}"
        with open(os.path.join(UPLOADS, name), "wb") as fh:
            fh.write(data)
        return JSONResponse({"id": f"upload/{name}", "name": given})

    @app.websocket("/ws")
    async def socket(websocket: WebSocket):
        await websocket.accept()
        manager.clients.add(websocket)
        manager.loop = asyncio.get_running_loop()

        # Build the greeting defensively. This touches the registry and the
        # language table, and if any of it raises, the socket closes with no
        # explanation and the page just says "disconnected" forever.
        try:
            hello = json.dumps({
                "type": "hello",
                "running": manager.running,
                "warm": manager.warm,
                "settings": manager.settings,
                "model": manager.model_label(),
            })
        except Exception as exc:
            hello = json.dumps({
                "type": "hello", "running": False, "settings": {},
                "model": "small",
                "error": f"{type(exc).__name__}: {exc}",
            })
        await websocket.send_text(hello)

        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                action = message.get("action")

                if action == "settings":
                    incoming = message.get("settings") or {}
                    for key, value in incoming.items():
                        if key in manager.settings:
                            manager.settings[key] = value
                    await websocket.send_text(json.dumps({
                        "type": "settings",
                        "settings": manager.settings,
                        "model": manager.model_label(),
                    }))

                elif action == "start":
                    manager.start()

                elif action == "stop":
                    manager.stop()

                elif action == "play":
                    manager.play(str(message.get("clip") or ""))

                elif action == "warm":
                    manager.warm_up()

        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            manager.clients.discard(websocket)

    return app
