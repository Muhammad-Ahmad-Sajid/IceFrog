"""IceFrog demo API (FastAPI). Start from the demo\\backend folder:
    python -m uvicorn main:app --port 8000
If the frontend has been built (demo\\frontend\\dist), it is served at http://localhost:8000 as well."""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import core

app = FastAPI(title="IceFrog demo · Group 5")


class RunRequest(BaseModel):
    kind: str
    params: dict = {}


@app.get("/api/data")
def data():
    return core.collect_data()


@app.get("/api/telemetry")
def telemetry(since: int = 0):
    return core.TELEMETRY.since(since)


@app.get("/api/status")
def status(since: int = 0):
    return core.status(since)


@app.post("/api/run")
def run(req: RunRequest):
    try:
        return {"ok": True, "id": core.start_run(req.kind, req.params)}
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/stop")
def stop():
    core.stop_run()
    return {"ok": True}


@app.get("/api/image/{name}")
def image(name: str):
    path = os.path.normpath(os.path.join(core.RESULTS, name))
    if not path.startswith(core.RESULTS) or not path.endswith(".png") or not os.path.isfile(path):
        raise HTTPException(status_code=404)
    return FileResponse(path)


DIST = os.path.join(os.path.dirname(core.BACKEND), "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
