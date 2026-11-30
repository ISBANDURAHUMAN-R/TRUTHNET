<img width="1672" height="941" alt="image" src="https://github.com/user-attachments/assets/c0891d73-0e0f-481d-b630-c8a51bd96928" />

# ◈ TRUTHNET — Multimodal Deepfake Forensics & Media Authenticity Intelligence

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15%20%7C%20Torchvision-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests Passing](https://img.shields.io/badge/Tests-108%20Passing-brightgreen.svg)](tests/)
[![License-MIT](https://img.shields.io/badge/License-MIT-white.svg)](LICENSE)

## ◆ About the Project
**TRUTHNET** is an end-to-end, multimodal deepfake forensic intelligence platform engineered to identify, analyze, and attribute synthetic manipulations across images, videos, audio recordings, and audiovisual synchronization dynamics. Built as an empirical Machine Learning research system, TRUTHNET provides traceable, uncertainty-aware forensic reports with strict separation between neural predictions and signal-processing evidence.

```mermaid
flowchart TD
    A["INCOMING MEDIA<br/>Image | Video | Audio"] --> B["Container &<br/>Signature Validator"]

    subgraph Pipelines ["MULTIMODAL FORENSIC PIPELINES"]
        B --> C["Pipeline A<br/>Image Forensics"]
        B --> D["Pipeline B<br/>Video Forensics"]
        B --> E["Pipeline C<br/>Audio Forensics"]
        D & E --> F["Pipeline D<br/>Audio-Video Sync"]

        C --> M1["EfficientNet +<br/>Face Artifacts"]
        D --> M3["Video Temporal<br/>Analysis"]
        E --> M4["2D CNN Audio<br/>Spectrogram"]
        F --> M5["Cross-Modal<br/>Lip-Sync"]
    end

    subgraph Fusion ["DECISION INTELLIGENCE"]
        M1 & M3 & M4 & M5 --> G["Pipeline E<br/>Multimodal<br/>Fusion"]
        G --> H["Temperature<br/>Scaling &<br/>Uncertainty"]
        H --> I["Forensic Report<br/>JSON &<br/>SHA-256"]
    end

    I --> J["FINAL ASSESSMENT<br/>Authentic | Manipulated<br/>Inconclusive"]
```

## ❖ Key Features
- **Static Image & Facial Forensics (Phases 2–3):** EfficientNet-B0 deepfake classifier, boundary blending, FFT frequency & texture indicators, and Grad-CAM explainability.
- **Video Temporal Forensics (Phase 4):** Frame sampling, IoU/distance face tracking, inter-frame consistency, and temporal anomaly localization.
- **Audio Signal Forensics (Phases 5A–5B):** Log-Mel CNN architecture, spectral/acoustic artifact analysis, EER evaluation, and speaker-disjoint dataset validation.
- **Audio-Video Synchronization (Phase 6):** Timeline alignment, speech activity estimation, mouth motion correlation, and cross-modal offset detection.
- **Multimodal Intelligence Engine (Phases 7A–7F):** Cross-modal attention, `MultimodalTransformer`, `ReliabilityAwareMultimodalFusion`, uncertainty estimation, validation-only temperature scaling, gradient/ablation attribution, and SHA-256 verified JSON reports.
- **FastAPI Backend & Red-and-Black Web UI:** Interactive forensic console with media upload, one-click live synthetic demo, modality availability matrix, visualizations, and run history.

## ⬢ Technologies Used
- Python 3.11+
- PyTorch 2.15 & Torchvision
- OpenCV, Pillow, NumPy, SciPy & Scikit-learn
- FastAPI, Pydantic & Uvicorn
- HTML5 / CSS3 / Vanilla ES Modules (Red & Black Forensic UI)
- pytest

## § Requirements
- Python 3.11 or higher
- Virtual environment via `uv` or `venv` (CPU-compatible; optional CUDA support)
- Optional media tools (`ffmpeg`, `ffprobe`, `mediapipe`, `dlib`) for extended extraction backends

## ▲ Installation & Execution
```bash
# 1. Activate Virtual Environment
cd D:/WORKSPACE/AI-ML/TRUTHNET
.venv/Scripts/activate

# 2. Launch FastAPI Backend & Red-and-Black Web UI
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser

# 3. Run Full Automated Test Suite (Phases 1-8)
python -m pytest tests/ -v
```

## ※ Developer
Developer: ISBANDU RAHUMAN R  
GitHub: https://github.com/ISBANDURAHUMAN-R
