"""
TRUTHNET FastAPI Application Entry Point
Serves the REST API at /api and the Red & Black Web UI at /.
Usage:
  uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import settings
from backend.app.api.routes import router as api_router

app = FastAPI(
    title=settings.project_name,
    version=settings.api_version,
    description="TRUTHNET Multimodal Deepfake Forensics & Media Authenticity Intelligence",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")

if os.path.isdir(settings.frontend_root):
    app.mount("/", StaticFiles(directory=settings.frontend_root, html=True), name="frontend")
