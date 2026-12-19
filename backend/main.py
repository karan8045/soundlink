"""FastAPI server and WebSocket telemetry stream for SoundLink."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audio_io import AudioEngine
from .modem import (
    DEFAULT_TONE_MS,
    PROFILES,
    SAMPLE_RATE,
    SPEED_PRESETS,
    encode_message,
    generate_test_beacon,
    run_loopback,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

engine = AudioEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        engine.shutdown()


app = FastAPI(
    title="SoundLink Acoustic Modem",
    version="1.0.0",
    lifespan=lifespan,
)


class SendRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=256)
    mode: Literal["audible", "ultrasonic"] = "audible"
    tone_ms: int = Field(default=DEFAULT_TONE_MS, ge=20, le=500)
    gap_ms: Optional[int] = Field(default=None, ge=8, le=200)
    output_device: Optional[int] = None


class ListenerStartRequest(BaseModel):
    device: Optional[int] = None
    mode: Optional[Literal["audible", "ultrasonic"]] = None


class ModeRequest(BaseModel):
    mode: Literal["audible", "ultrasonic"]


class SensitivityRequest(BaseModel):
    threshold_scale: float = Field(..., ge=0.25, le=4.0)


class TestToneRequest(BaseModel):
    mode: Literal["audible", "ultrasonic"] = "audible"
    output_device: Optional[int] = None


class LoopbackRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=256)
    mode: Literal["audible", "ultrasonic"] = "audible"
    tone_ms: int = Field(default=DEFAULT_TONE_MS, ge=20, le=500)
    gap_ms: Optional[int] = Field(default=None, ge=8, le=200)
    noise_level: float = Field(default=0.0, ge=0.0, le=0.5)
    replay_waterfall: bool = True


@app.get("/api/status")
async def get_status():
    return {
        "mode": engine.mode,
        "listening": engine.listening,
        "transmitting": engine.transmitting,
        "threshold_scale": engine.decoder.threshold_scale,
        "profiles": {
            key: {
                "name": p.name,
                "label": p.label,
                "freq_0": p.freq_0,
                "freq_1": p.freq_1,
                "freq_sync": p.freq_sync,
                "spec_min": p.spec_min,
                "spec_max": p.spec_max,
                "tolerance_hz": p.tolerance_hz,
            }
            for key, p in PROFILES.items()
        },
        "speed_presets": SPEED_PRESETS,
        "error": engine.last_error,
    }


@app.get("/api/devices")
async def get_devices():
    return engine.list_devices()


@app.post("/api/mode")
async def set_mode(req: ModeRequest):
    active = engine.set_mode(req.mode)
    return {"mode": active, "profile": PROFILES[active].symbol_freqs}


@app.post("/api/sensitivity")
async def set_sensitivity(req: SensitivityRequest):
    scale = engine.set_sensitivity(req.threshold_scale)
    return {"threshold_scale": scale}


@app.post("/api/send")
async def send_message(req: SendRequest):
    try:
        encoded = encode_message(
            message=req.message,
            mode=req.mode,
            tone_ms=req.tone_ms,
            gap_ms=req.gap_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Ensure receiver is synced to the same mode when transmitting on the same laptop
    engine.set_mode(req.mode)

    try:
        engine.play_encoded(encoded, device=req.output_device, blocking=False)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    meta = encoded.to_metadata()
    meta["status"] = "transmitting"
    return meta


@app.post("/api/stop")
async def stop_tx():
    engine.stop_playback()
    return {"transmitting": False}


@app.post("/api/listener/start")
async def listener_start(req: Optional[ListenerStartRequest] = None):
    if req is not None and req.mode is not None:
        engine.set_mode(req.mode)
    device = req.device if req is not None else None
    try:
        return engine.start_listener(device=device)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/listener/stop")
async def listener_stop():
    return engine.stop_listener()


@app.post("/api/test-tone")
async def play_test_tone(req: TestToneRequest):
    engine.set_mode(req.mode)
    audio, duration_s = generate_test_beacon(mode=req.mode, sample_rate=SAMPLE_RATE)
    try:
        engine.play_waveform(audio, sample_rate=SAMPLE_RATE, device=req.output_device, blocking=False)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    profile = PROFILES[req.mode]
    return {
        "mode": req.mode,
        "duration_s": round(duration_s, 3),
        "sequence": ["SYNC", "0", "1", "SYNC"],
        "freqs": profile.symbol_freqs,
    }


@app.post("/api/loopback")
async def loopback_test(req: LoopbackRequest):
    try:
        encoded, decoded, frames = run_loopback(
            message=req.message,
            mode=req.mode,
            tone_ms=req.tone_ms,
            gap_ms=req.gap_ms,
            noise_level=req.noise_level,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    engine.set_mode(req.mode)
    pkt_dict = {}
    if req.replay_waterfall:
        pkt_dict = engine.enqueue_loopback_replay(encoded, decoded, frames)

    meta = encoded.to_metadata()
    return {
        **meta,
        "ok": decoded is not None and decoded.crc_valid and decoded.decoded_message == req.message,
        "decoded_message": decoded.decoded_message if decoded else "",
        "crc_valid": bool(decoded.crc_valid) if decoded else False,
        "crc_expected": decoded.crc_expected if decoded else None,
        "crc_received": decoded.crc_received if decoded else None,
        "state": decoded.state if decoded else "CRC_ERROR",
        "error": decoded.error if decoded else "No packet decoded from loopback waveform.",
        "packet_id": pkt_dict.get("packet_id"),
        "frames_analyzed": len(frames),
        "source": "loopback",
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = engine.get_telemetry()
            await ws.send_json(payload)
            await asyncio.sleep(0.04)  # ~25 Hz telemetry stream
    except WebSocketDisconnect:
        return
    except Exception:
        return


# Serve static frontend files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/style.css")
async def style_css():
    return FileResponse(str(FRONTEND_DIR / "style.css"), media_type="text/css")


@app.get("/app.js")
async def app_js():
    return FileResponse(str(FRONTEND_DIR / "app.js"), media_type="application/javascript")
