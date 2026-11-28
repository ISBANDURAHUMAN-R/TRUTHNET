# TRUTHNET — Multimodal Deepfake Forensics & Media Authenticity Intelligence

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15%20%7C%20Torchvision-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18%20%7C%20TypeScript-61dafb.svg)](https://react.dev/)
[![License-MIT](https://img.shields.io/badge/License-MIT-white.svg)](LICENSE)
[![Tests Passing](https://img.shields.io/badge/Tests-5%20Passing-brightgreen.svg)](tests/)

---

## 1. Project Overview & Mission

**TRUTHNET** is an end-to-end, multimodal deepfake forensic intelligence platform engineered to identify, analyze, and attribute synthetic manipulations across images, videos, audio recordings, and audiovisual synchronization dynamics.

Built as an empirical Data Science and Machine Learning research system, TRUTHNET provides verifiable, evidence-based forensic insights rather than opaque, uncalibrated confidence scores.

### Key Capabilities
- **Static Image Forensics**: Evaluates facial boundary blending artifacts, texture irregularities, and compression inconsistencies using deep transfer backbones (EfficientNet-B0 and Vision Transformers).
- **Video Temporal Forensics**: Analyzes inter-frame consistency, motion continuity, and visual flickering across consecutive video frames to localize suspicious timestamps.
- **Audio Signal Forensics**: Examines Log-Mel Spectrograms and acoustic spectral signatures to detect vocoder synthesis artifacts, phase incoherence, and cloned voices.
- **Audio-Visual Lip-Sync Verification**: Cross-examines facial mouth aperture dynamics against speech acoustic energy to reveal out-of-sync voice dubbing and lip manipulation.
- **Calibrated Multimodal Fusion**: Aggregates independent forensic pipelines with temperature scaling, uncertainty estimation, and missing-modality handling.
- **Explainable AI (XAI)**: Generates Grad-CAM spatial heatmaps and anomaly timelines that clearly distinguish between model attention and verified physical evidence.

---

## 2. System Architecture

```mermaid
flowchart TD
    A(["&nbsp;&nbsp;&nbsp; INCOMING MEDIA &nbsp;&nbsp;&nbsp;<br/>&nbsp; Image • Video • Audio &nbsp;"]) --> B["&nbsp; Container &amp; &nbsp;<br/>&nbsp; Signature Validator &nbsp;"]

    subgraph Pipelines ["&nbsp; MULTIMODAL FORENSIC PIPELINES &nbsp;"]
        B --> C["&nbsp; Pipeline A: &nbsp;<br/>&nbsp; Image Forensics &nbsp;"]
        B --> D["&nbsp; Pipeline B: &nbsp;<br/>&nbsp; Video Forensics &nbsp;"]
        B --> E["&nbsp; Pipeline C: &nbsp;<br/>&nbsp; Audio Forensics &nbsp;"]
        D & E --> F["&nbsp; Pipeline D: &nbsp;<br/>&nbsp; Audio-Video Sync &nbsp;"]

        C --> M1["&nbsp; Model 1 &amp; 2: &nbsp;<br/>&nbsp; EfficientNet + &nbsp;<br/>&nbsp; Face Artifacts &nbsp;"]
        D --> M3["&nbsp; Model 3: &nbsp;<br/>&nbsp; Video Temporal &nbsp;<br/>&nbsp; LSTM / ViT &nbsp;"]
        E --> M4["&nbsp; Model 4: &nbsp;<br/>&nbsp; 2D CNN Audio &nbsp;<br/>&nbsp; Spectrogram &nbsp;"]
        F --> M5["&nbsp; Model 5: &nbsp;<br/>&nbsp; Viseme-Phoneme &nbsp;<br/>&nbsp; Lip-Sync Detector &nbsp;"]
    end

    subgraph Fusion ["&nbsp; DECISION INTELLIGENCE &nbsp;"]
        M1 & M3 & M4 & M5 --> G["&nbsp; Pipeline E: &nbsp;<br/>&nbsp; Multimodal Late &nbsp;<br/>&nbsp; Evidence Fusion &nbsp;"]
        G --> H["&nbsp; Temperature Scaling &nbsp;<br/>&nbsp; &amp; Uncertainty Metric &nbsp;"]
        H --> I["&nbsp; Forensic Report Engine &nbsp;<br/>&nbsp; (PDF / JSON / SHA-256) &nbsp;"]
    end

    I --> J(["&nbsp;&nbsp;&nbsp; FINAL ASSESSMENT &nbsp;&nbsp;&nbsp;<br/>&nbsp; Verified • Suspicious • Inconclusive &nbsp;"])
```

---

## 3. Technology Stack

- **Core Language**: Python 3.11+
- **Machine Learning**: PyTorch 2.15, Torchvision 0.29, Scikit-learn 1.9, SciPy 1.17, NumPy 1.26
- **Computer Vision & Audio**: OpenCV Headless 4.11, Pillow 13.0, Web Audio / Signal Processing
- **Backend API**: FastAPI 0.165, Pydantic 2.14, SQLAlchemy 2.1, Uvicorn 0.55
- **Frontend Intelligence**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Framer Motion
- **Quality Assurance**: pytest 9.2, pytest-asyncio, HTTPX

---

## 4. Hardware Optimization & Storage Profile

TRUTHNET is engineered to operate on resource-constrained development systems as well as high-performance GPU clusters:

- **Host Assessment**: Intel Core i5-6300U (2 cores, 4 threads, 8 GB RAM, 89.3 GB free disk space on Drive `D:\`).
- **Dual Execution Modes**:
  - **Lightweight / Edge Mode**: CPU-optimized inference, sub-sampling at 2 FPS, quantized EfficientNet-B0 backbone, memory ceiling under 1.5 GB RAM.
  - **Research Grade Mode**: CUDA acceleration (when available), multi-crop spatial evaluation, deep temporal sequence modeling.
- **Dataset Storage Policy**:
  - Full academic sets (FaceForensics++ at ~500 GB, DFDC at ~470 GB) are accessed via remote evaluation protocols or structured representative subsets (~12 GB total storage footprint) to avoid exhausting local storage.

---

## 5. Quickstart & Installation

```bash
# 1. Clone or navigate to the TRUTHNET repository
cd D:/WORKSPACE/AI-ML/TRUTHNET

# 2. Virtual environment is initialized via uv (Python 3.11)
.venv/Scripts/activate

# 3. Verify installation and run test suite
pytest -v
```

---

## 6. Implementation Roadmap

- [x] **Phase 1: Project foundation, repository structure, dataset tooling and preprocessing**
- [ ] **Phase 2: Image deepfake classifier with training and evaluation**
- [ ] **Phase 3: Facial manipulation analysis and explainability**
- [ ] **Phase 4: Video frame detection and temporal anomaly analysis**
- [ ] **Phase 5: Audio forensic detection**
- [ ] **Phase 6: Audio-video synchronization**
- [ ] **Phase 7: Multimodal evidence fusion**
- [ ] **Phase 8: FastAPI backend and PostgreSQL persistence**
- [ ] **Phase 9: Frontend and forensic dashboard**
- [ ] **Phase 10: PDF reports, testing, security and optimization**
- [ ] **Phase 11: Cross-dataset research evaluation and final documentation**

---

## 7. License & Attribution

Developed by **Isbandu Rahuman R.**  
Project licensed under the [MIT License](LICENSE).
