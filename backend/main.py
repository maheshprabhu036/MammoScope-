"""
MammoScope — Portable backend that serves both the API and the frontend.
Run with:
    python -m uvicorn main:app --port 8000
    Then open http://localhost:8000 in your browser.
"""
import os
import shutil
import tempfile
import traceback
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import json

import pipeline

app = FastAPI(title="MammoScope — Breast Quadrant/Clock Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

_sessions = {}


@app.on_event("startup")
def startup():
    pipeline.load_models()


@app.get("/api/health")
def health():
    return {"status": "ok", "device": pipeline.device}


@app.post("/api/detect_anatomy")
async def detect_anatomy(cc_image: UploadFile = File(...), mlo_image: UploadFile = File(...)):
    if not cc_image.filename or not mlo_image.filename:
        raise HTTPException(status_code=400, detail="Both cc_image and mlo_image files are required.")

    session_id = str(uuid.uuid4())
    tmp_dir = tempfile.mkdtemp(prefix=f"pipeline_{session_id}_")

    try:
        cc_ext = os.path.splitext(cc_image.filename)[1] or ".jpg"
        mlo_ext = os.path.splitext(mlo_image.filename)[1] or ".jpg"
        cc_path = os.path.join(tmp_dir, f"cc{cc_ext}")
        mlo_path = os.path.join(tmp_dir, f"mlo{mlo_ext}")

        with open(cc_path, "wb") as f:
            shutil.copyfileobj(cc_image.file, f)
        with open(mlo_path, "wb") as f:
            shutil.copyfileobj(mlo_image.file, f)

        _sessions[session_id] = {"cc_path": cc_path, "mlo_path": mlo_path, "tmp_dir": tmp_dir}

        try:
            result = pipeline.detect_anatomy_phase(cc_path, mlo_path)
        except Exception as exc:
            traceback.print_exc()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            del _sessions[session_id]
            raise HTTPException(status_code=500, detail=f"Detection error: {exc}")

        result["session_id"] = session_id
        return result

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if session_id in _sessions:
            del _sessions[session_id]
        raise HTTPException(status_code=500, detail=f"Detection error: {exc}")


@app.post("/api/detect_nipple")
async def detect_nipple(
    session_id: str = Form(...),
    mlo_cw_polyline: Optional[str] = Form(None),
):
    if session_id not in _sessions:
        raise HTTPException(status_code=400, detail="Invalid or expired session. Please re-upload images.")

    session = _sessions[session_id]
    cc_path = session["cc_path"]
    mlo_path = session["mlo_path"]

    mlo_cw_polyline_parsed = None
    if mlo_cw_polyline:
        try:
            mlo_cw_polyline_parsed = json.loads(mlo_cw_polyline)
        except json.JSONDecodeError:
            pass

    try:
        result = pipeline.detect_nipple_phase(cc_path, mlo_path, mlo_cw_polyline_parsed)
        session["_mlo_m"] = result.get("_mlo_m")
        session["_mlo_b"] = result.get("_mlo_b")
        session["_cc_m"] = result.get("_cc_m")
        session["_cc_b"] = result.get("_cc_b")
        session["_auto_mlo_nipple"] = result.get("mlo_nipple")
        session["_auto_cc_nipple"] = result.get("cc_nipple")
        result.pop("_mlo_m", None)
        result.pop("_mlo_b", None)
        result.pop("_cc_m", None)
        result.pop("_cc_b", None)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Nipple detection error: {exc}")

    return result


@app.post("/api/analyze")
async def analyze(
    session_id: str = Form(...),
    mlo_nipple: Optional[str] = Form(None),
    cc_nipple: Optional[str] = Form(None),
):
    if session_id not in _sessions:
        raise HTTPException(status_code=400, detail="Invalid or expired session. Please re-upload images.")

    session = _sessions[session_id]
    cc_path = session["cc_path"]
    mlo_path = session["mlo_path"]
    tmp_dir = session["tmp_dir"]

    mlo_nipple_override = None
    cc_nipple_override = None
    if mlo_nipple:
        try:
            mlo_nipple_override = json.loads(mlo_nipple)
        except json.JSONDecodeError:
            pass
    if cc_nipple:
        try:
            cc_nipple_override = json.loads(cc_nipple)
        except json.JSONDecodeError:
            pass

    try:
        final_mlo_nipple = mlo_nipple_override if mlo_nipple_override else session.get("_auto_mlo_nipple")
        final_cc_nipple = cc_nipple_override if cc_nipple_override else session.get("_auto_cc_nipple")

        result = pipeline.analyze_phase(
            cc_path, mlo_path,
            session.get("_mlo_m"), session.get("_mlo_b"),
            session.get("_cc_m"), session.get("_cc_b"),
            final_mlo_nipple, final_cc_nipple
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis error: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if session_id in _sessions:
            del _sessions[session_id]

    return result


# --- Serve the built frontend ---
if os.path.isdir(os.path.join(FRONTEND_DIR, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")), name="assets")

@app.get("/favicon.svg")
async def favicon():
    return FileResponse(os.path.join(FRONTEND_DIR, "favicon.svg"))

@app.get("/icons.svg")
async def icons():
    return FileResponse(os.path.join(FRONTEND_DIR, "icons.svg"))

@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    file_path = os.path.join(FRONTEND_DIR, full_path)
    if full_path and os.path.isfile(file_path):
        return FileResponse(file_path)
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
