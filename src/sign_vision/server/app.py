"""FastAPI application exposing live MJPEG video, WebSocket robot events, and Studio UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import mimetypes
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from sign_vision import __version__
from sign_vision.server.pipeline import SignVisionService, SignVisionServiceConfig

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    service: Optional[SignVisionService] = None,
    config: Optional[SignVisionServiceConfig] = None,
    *,
    manage_lifecycle: bool = True,
) -> FastAPI:
    """Creates a configured FastAPI application bound to a `SignVisionService`."""
    svc = service or SignVisionService(config=config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if manage_lifecycle:
            svc.start()
        try:
            yield
        finally:
            if manage_lifecycle:
                svc.stop()

    app = FastAPI(
        title="SignVision Studio & Robot Telemetry API",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service = svc

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        st = svc.get_state()
        return {
            "status": "ok" if st.get("running") else "stopped",
            "version": __version__,
            "backend": st.get("backend"),
            "delegate": st.get("delegate"),
            "engine_mode": st.get("engine_mode"),
            "pipeline_fps": st.get("pipeline_fps"),
            "latency_ms": st.get("latency_ms"),
            "synthetic": st.get("synthetic"),
        }

    @app.get("/api/catalog")
    async def catalog() -> Dict[str, Any]:
        return {"signs": svc.get_catalog()}

    @app.get("/api/state")
    async def state() -> Dict[str, Any]:
        return svc.get_state()

    @app.get("/api/events")
    async def recent_events(limit: int = 20) -> Dict[str, Any]:
        return {"events": svc.get_recent_events(limit=max(1, min(100, limit)))}

    @app.post("/api/controls")
    async def controls(payload: Dict[str, Any]) -> Dict[str, Any]:
        return svc.update_controls(payload)

    @app.post("/api/teach/{label}")
    async def teach_sign(label: str) -> Dict[str, Any]:
        try:
            return svc.start_teach(label)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/teach")
    async def clear_all_templates() -> Dict[str, Any]:
        return svc.clear_templates(None)

    @app.delete("/api/teach/{label}")
    async def clear_sign_templates(label: str) -> Dict[str, Any]:
        return svc.clear_templates(label)

    @app.get("/assets/signs/{filename}")
    async def sign_asset(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = svc.assets_dir / safe_name
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Sign card asset not found: {safe_name}")
        media_type = mimetypes.guess_type(target.name)[0] or "image/png"
        return FileResponse(target, media_type=media_type)

    @app.get("/stream/mjpeg")
    async def mjpeg_stream() -> StreamingResponse:
        async def _generator():
            last_seq = -1
            while svc.is_running:
                jpeg, seq = await asyncio.to_thread(svc.wait_for_jpeg, last_seq, 0.4)
                if jpeg is None or seq == last_seq:
                    await asyncio.sleep(0.02)
                    continue
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n"
                )

        return StreamingResponse(_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        last_ev_seq = -1
        try:
            while True:
                st = svc.get_state()
                ev_seq = int(st.get("event_seq", 0))
                recent = svc.get_recent_events(limit=1)
                latest_ev = recent[-1] if (recent and ev_seq > last_ev_seq and ev_seq > 0) else None
                if latest_ev is not None:
                    last_ev_seq = ev_seq
                await websocket.send_json({"type": "telemetry", "state": st, "committed_event": latest_ev})
                await asyncio.sleep(0.06)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app
