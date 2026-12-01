# ◈ TRUTHNET — Multimodal Deepfake Forensics & Media Authenticity Intelligence

<p align="center">
  <img src="https://github.com/user-attachments/assets/c0891d73-0e0f-481d-b630-c8a51bd96928" alt="TRUTHNET Interface Preview" width="100%">
</p>

<p align="center">
  An end-to-end multimodal forensic intelligence platform for detecting synthetic media and analyzing media authenticity.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.15">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Tests-108_Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="108 Tests Passing">
  <img src="https://img.shields.io/badge/Computer_Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Deep_Learning-Multimodal-8A2BE2?style=for-the-badge" alt="Multimodal Deep Learning">
</p>

---

## ✴︎ About

**TRUTHNET** is an end-to-end multimodal deepfake forensic intelligence platform engineered to identify, analyze, and attribute synthetic manipulations across images, videos, audio recordings, and audiovisual synchronization dynamics.

Built as an empirical machine learning research system, TRUTHNET produces traceable, uncertainty-aware forensic reports while maintaining a strict separation between neural predictions and signal-processing evidence.

## ❖ Key Features

- **Static Image & Facial Forensics (Phases 2–3):** EfficientNet-B0 deepfake classification, boundary blending analysis, FFT frequency and texture indicators, and Grad-CAM explainability.
- **Video Temporal Forensics (Phase 4):** Frame sampling, IoU and distance-based face tracking, inter-frame consistency analysis, and temporal anomaly localization.
- **Audio Signal Forensics (Phases 5A–5B):** Log-Mel CNN architecture, spectral and acoustic artifact analysis, EER evaluation, and speaker-disjoint dataset validation.
- **Audio-Video Synchronization (Phase 6):** Timeline alignment, speech activity estimation, mouth-motion correlation, and cross-modal offset detection.
- **Multimodal Intelligence Engine (Phases 7A–7F):** Cross-modal attention, `MultimodalTransformer`, `ReliabilityAwareMultimodalFusion`, uncertainty estimation, validation-only temperature scaling, gradient and ablation attribution, and SHA-256 verified JSON reports.
- **FastAPI Backend & Forensic Web UI:** Red-and-black interface with media uploads, synthetic demonstrations, modality availability matrix, visualizations, and analysis history.

## ➴ System Architecture

```mermaid
flowchart TD
    A["Incoming Media"] --> B["Container and Signature Validator"]

    subgraph Pipelines["Multimodal Forensic Pipelines"]
        B --> C["Image Forensics"]
        B --> D["Video Forensics"]
        B --> E["Audio Forensics"]

        D --> F["Audio-Video Synchronization"]

        C --> G["EfficientNet and Facial Artifacts"]
        D --> H["Video Temporal Analysis"]
        E --> I["2D CNN Audio Spectrogram"]
        F --> J["Cross-Modal Lip Sync Analysis"]
    end

    subgraph Intelligence["Decision Intelligence"]
        G --> K["Multimodal Fusion"]
        H --> K
        I --> K
        J --> K

        K --> L["Uncertainty Estimation"]
        L --> M["Temperature Scaling"]
        M --> N["Forensic Report Generation"]
    end

    N --> O["SHA-256 Verification"]
    O --> P["Final Assessment"]

    P --> Q["Authentic"]
    P --> R["Manipulated"]
    P --> S["Inconclusive"]
```

## ⬢ Technologies Used

- **Language:** Python 3.11+
- **Deep Learning:** PyTorch 2.15, Torchvision
- **Computer Vision:** OpenCV, Pillow
- **Scientific Computing:** NumPy, SciPy, Scikit-learn
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** HTML5, CSS3, Vanilla JavaScript ES Modules
- **Testing:** pytest

## ⟡ Requirements

- Python 3.11 or higher
- Virtual environment using `uv` or `venv`
- CPU-compatible execution; CUDA support is optional
- Optional media tools for extended extraction backends:
  - FFmpeg
  - FFprobe
  - MediaPipe
  - dlib

## ▲ Installation

**1. Navigate to the project and activate the virtual environment**

```bash
cd D:/WORKSPACE/AI-ML/TRUTHNET
.venv/Scripts/activate
```

**2. Launch the FastAPI backend and web interface**

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open the application:

```text
http://127.0.0.1:8000
```

**3. Run the automated test suite**

```bash
python -m pytest tests/ -v
```

## ※ Developer

**Created, Developed & Owned by Isbandu Rahuman R**

GitHub: [ISBANDURAHUMAN-R](https://github.com/ISBANDURAHUMAN-R)

TRUTHNET is an independently developed multimodal deepfake forensics and media authenticity intelligence platform.
