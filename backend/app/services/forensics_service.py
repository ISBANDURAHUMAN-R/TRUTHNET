"""
TRUTHNET Backend Forensics Service
Bridges FastAPI uploads/requests to the Phase 3-7 TRUTHNET pipelines
without fabricating predictions or modifying Phase 1-7 logic.
"""

import glob
import json
import os
import shutil
import sys
import uuid
import wave
from typing import Dict, Any, List, Optional
import cv2
import numpy as np
import torch

from backend.app.core.config import settings
from ml.multimodal_intelligence.pipeline import MultimodalIntelligencePipeline


class ForensicsService:
    """Executes TRUTHNET multimodal analyses and manages run artifacts."""

    @staticmethod
    def _check_module(name: str) -> bool:
        try:
            __import__(name)
            return True
        except Exception:
            return False

    @classmethod
    def get_capabilities(cls) -> Dict[str, Any]:
        os.makedirs(settings.reports_root, exist_ok=True)
        ckpts = []
        if os.path.exists(settings.experiments_root):
            for p in glob.glob(os.path.join(settings.experiments_root, "**", "*.pt"), recursive=True):
                ckpts.append(os.path.relpath(p, settings.repo_root).replace("\\", "/"))

        return {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": settings.default_device,
            "optional_dependencies": {
                "ffmpeg": shutil.which("ffmpeg") is not None,
                "ffprobe": shutil.which("ffprobe") is not None,
                "mediapipe": cls._check_module("mediapipe"),
                "dlib": cls._check_module("dlib"),
                "torchaudio": cls._check_module("torchaudio"),
                "librosa": cls._check_module("librosa"),
                "soundfile": cls._check_module("soundfile"),
                "matplotlib": cls._check_module("matplotlib"),
            },
            "discovered_checkpoints": sorted(ckpts),
            "implemented_phases": [
                "Phase 1: Preprocessing & Manifests",
                "Phase 2: EfficientNet-B0 Image Classifier",
                "Phase 3: Facial Forensics & Grad-CAM",
                "Phase 4: Video Temporal Forensics",
                "Phase 5A/5B: Audio Forensics & Training",
                "Phase 6: Audio-Video Synchronization",
                "Phase 7A-7F: Multimodal Intelligence Engine",
            ],
        }

    @staticmethod
    def _attach_artifact_urls(report: Dict[str, Any], run_id: str, run_dir: str) -> Dict[str, Any]:
        artifacts: List[Dict[str, str]] = []
        for root, _, files in os.walk(run_dir):
            for fname in sorted(files):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".json")):
                    full = os.path.join(root, fname)
                    rel = os.path.relpath(full, run_dir).replace("\\", "/")
                    artifacts.append({
                        "name": fname,
                        "relative_path": rel,
                        "url": f"/api/artifacts/{run_id}/{rel}",
                        "kind": "image" if fname.lower().endswith((".png", ".jpg", ".jpeg")) else "json",
                    })
        report["web_run"] = {
            "run_id": run_id,
            "artifacts": artifacts,
            "report_url": f"/api/reports/{run_id}",
        }
        return report

    @classmethod
    def run_analysis(
        cls,
        image_path: Optional[str] = None,
        video_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        image_checkpoint_path: Optional[str] = None,
        audio_checkpoint_path: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        rid = run_id or uuid.uuid4().hex[:12]
        run_dir = os.path.join(settings.reports_root, rid)
        os.makedirs(run_dir, exist_ok=True)

        def _resolve_ckpt(p: Optional[str]) -> Optional[str]:
            if not p or not p.strip():
                return None
            p = p.strip()
            return p if os.path.isabs(p) else os.path.join(settings.repo_root, p)

        pipeline = MultimodalIntelligencePipeline(
            checkpoint_path=_resolve_ckpt(checkpoint_path),
            device=settings.default_device,
            image_checkpoint_path=_resolve_ckpt(image_checkpoint_path),
            audio_checkpoint_path=_resolve_ckpt(audio_checkpoint_path),
        )
        report = pipeline.analyze(
            image_path=image_path,
            video_path=video_path,
            audio_path=audio_path,
            output_dir=run_dir,
        )
        report = cls._attach_artifact_urls(report, rid, run_dir)
        report_path = os.path.join(run_dir, "multimodal_forensic_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        return report

    @classmethod
    def run_synthetic_demo(cls) -> Dict[str, Any]:
        rid = f"demo_{uuid.uuid4().hex[:8]}"
        run_dir = os.path.join(settings.reports_root, rid)
        upload_dir = os.path.join(run_dir, "uploads")
        os.makedirs(upload_dir, exist_ok=True)

        img_path = os.path.join(upload_dir, "synthetic_sample.png")
        aud_path = os.path.join(upload_dir, "synthetic_tone_440hz.wav")

        # Deterministic synthetic image + 16kHz WAV tone
        canvas = np.full((160, 160, 3), 24, dtype=np.uint8)
        cv2.circle(canvas, (80, 80), 48, (180, 180, 190), -1)
        cv2.imwrite(img_path, canvas)

        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sig = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)
        with wave.open(aud_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sig.tobytes())

        return cls.run_analysis(image_path=img_path, audio_path=aud_path, run_id=rid)

    @classmethod
    def list_reports(cls, limit: int = 25) -> List[Dict[str, Any]]:
        if not os.path.exists(settings.reports_root):
            return []
        entries = []
        for rid in os.listdir(settings.reports_root):
            rpath = os.path.join(settings.reports_root, rid, "multimodal_forensic_report.json")
            if os.path.isfile(rpath):
                try:
                    with open(rpath, "r", encoding="utf-8") as f:
                        rep = json.load(f)
                    entries.append({
                        "run_id": rid,
                        "timestamp_utc": rep.get("timestamp_utc"),
                        "input_mode": (rep.get("input_metadata") or {}).get("input_mode"),
                        "decision": (rep.get("decision") or {}).get("decision"),
                        "inference_status": (rep.get("learned_fusion_result") or {}).get("inference_status"),
                        "report_sha256": (rep.get("integrity") or {}).get("report_sha256"),
                        "modality_availability": rep.get("modality_availability") or {},
                    })
                except Exception:
                    continue
        entries.sort(key=lambda x: x.get("timestamp_utc") or "", reverse=True)
        return entries[:limit]

    @classmethod
    def get_report(cls, run_id: str) -> Optional[Dict[str, Any]]:
        safe_id = os.path.basename(run_id)
        rpath = os.path.join(settings.reports_root, safe_id, "multimodal_forensic_report.json")
        if not os.path.isfile(rpath):
            return None
        with open(rpath, "r", encoding="utf-8") as f:
            return json.load(f)
