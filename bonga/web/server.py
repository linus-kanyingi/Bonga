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
import json
import os
import threading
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
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    FASTAPI_ERROR = None
except ImportError as exc:      # the web UI is optional
    FastAPI = WebSocket = WebSocketDisconnect = None
    FileResponse = JSONResponse = None
    FASTAPI_ERROR = exc

from bonga.config import LANGUAGES, ORIGINAL, ASRConfig, AudioConfig, BongaConfig, MTConfig
from bonga.pipeline import BongaPipeline
from bonga.registry import load_registry, model_for_session, tier
from bonga.stream import StreamEvent, StreamingSession

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "static", "index.html")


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
            "silence_ms": 1000,
            "batch_seconds": 5.0,
            "sensitivity": 3.5,
            "device": None,
            "beam": 5,
            "hotwords": "",
            "partials": True,
            "partial_model": "tiny",
            "patience": 1.6,
            "routing": True,
        }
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
            tuned = sorted({entries[c].model for c in self.settings["expect"]
                            if c in entries})
            if tuned:
                return f"small, then {', '.join(tuned)} per sentence"
        return model_for_session(self.settings["expect"], "small")

    def start(self) -> None:
        with self._lock:
            if self.running:
                return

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
            # Provisional: a small model's read of a sentence still being
            # spoken. Replaced the moment the real transcript lands.
            self.broadcast({"type": "partial", "text": event.text,
                            "seconds": event.meta.get("seconds", 0)})

        elif event.kind == "transcript":
            # The words are known; translation is still running. Showing
            # them now instead of waiting saves the speaker several seconds
            # of looking at an empty screen.
            self.broadcast({"type": "transcript", "text": event.text,
                            "language": event.meta.get("language", "")})

        elif event.kind == "result":
            result = event.result
            self.broadcast({
                "type": "result",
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
            })

        elif event.kind == "backlog":
            self.broadcast({"type": "warning", "text": event.text})

        elif event.kind == "error":
            self.broadcast({"type": "warning", "text": event.text})


def create_app():
    if FASTAPI_ERROR is not None:
        raise RuntimeError(
            "The web UI needs FastAPI.\n"
            "  pip install fastapi uvicorn"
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

        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            manager.clients.discard(websocket)

    return app
