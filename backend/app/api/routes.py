"""
TRUTHNET FastAPI Routes
"""

import os
import shutil
import uuid
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.app.core.config import settings
from backend.app.schemas.forensics import HealthResponse, CapabilitiesResponse
from backend.app.services.forensics_service import ForensicsService

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        project=settings.project_name,
        version=settings.api_version,
    )


@router.get("/system/capabilities", response_model=CapabilitiesResponse)
def get_capabilities():
    return ForensicsService.get_capabilities()


@router.get("/reports")
def list_reports():
    return {"reports": ForensicsService.list_reports()}


@router.get("/reports/{run_id}")
def get_report(run_id: str):
    rep = ForensicsService.get_report(run_id)
    if rep is None:
        raise HTTPException(status_code=404, detail=f"Report not found for run_id '{run_id}'.")
    return rep


@router.post("/analyze/demo")
def analyze_demo():
    return ForensicsService.run_synthetic_demo()


@router.post("/analyze/multimodal")
async def analyze_multimodal(
    image: Optional[UploadFile] = File(default=None),
    video: Optional[UploadFile] = File(default=None),
    audio: Optional[UploadFile] = File(default=None),
    checkpoint_path: Optional[str] = Form(default=None),
    image_checkpoint_path: Optional[str] = Form(default=None),
    audio_checkpoint_path: Optional[str] = Form(default=None),
):
    if image is None and video is None and audio is None:
        raise HTTPException(
            status_code=400,
            detail="At least one media file (image, video, or audio) must be uploaded.",
        )

    rid = uuid.uuid4().hex[:12]
    upload_dir = os.path.join(settings.reports_root, rid, "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    def _save_upload(up: Optional[UploadFile], prefix: str) -> Optional[str]:
        if up is None or not up.filename:
            return None
        safe_name = os.path.basename(up.filename)
        dest = os.path.join(upload_dir, f"{prefix}_{safe_name}")
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(up.file, out_f)
        return dest

    img_p = _save_upload(image, "img")
    vid_p = _save_upload(video, "vid")
    aud_p = _save_upload(audio, "aud")

    return ForensicsService.run_analysis(
        image_path=img_p,
        video_path=vid_p,
        audio_path=aud_p,
        checkpoint_path=checkpoint_path,
        image_checkpoint_path=image_checkpoint_path,
        audio_checkpoint_path=audio_checkpoint_path,
        run_id=rid,
    )


@router.get("/artifacts/{run_id}/{artifact_path:path}")
def get_artifact(run_id: str, artifact_path: str):
    safe_id = os.path.basename(run_id)
    run_root = os.path.abspath(os.path.join(settings.reports_root, safe_id))
    target = os.path.abspath(os.path.join(run_root, artifact_path))
    if not target.startswith(run_root + os.sep) or not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(target)
