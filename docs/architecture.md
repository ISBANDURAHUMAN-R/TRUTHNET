# TRUTHNET — System Architecture & Forensic Pipeline Specification

## 1. Executive System Overview
TRUTHNET is a multimodal forensic intelligence system engineered to systematically investigate, detect, and attribute digital manipulations across static imagery, video streams, acoustic speech, and cross-modal lip-sync dynamics.

Rather than collapsing all evidence into a single opaque classification score, TRUTHNET preserves independent modality outputs, quantifies model uncertainty, and attributes suspicious localized regions.

---

## 2. Core Processing Pipelines

```mermaid
flowchart TD
    MediaInput["Media Upload: Image / Video / Audio"] --> TypeRouter{"Container & MIME Router"}

    %% PIPELINE A: IMAGE
    TypeRouter -->|"Static Image"| PipeA["Pipeline A: Image Forensics"]
    subgraph PipelineA ["Pipeline A: Image Forensics"]
        PipeA --> ValImg["File Signature & SHA-256 Validation"]
        ValImg --> FaceDet["Face Detection & Bounding Box Extraction"]
        FaceDet --> Quality["Compression & Texture Quality Assessment"]
        Quality --> ModelImg["Model 1: Binary Image Deepfake Classifier (EfficientNet / ViT)"]
        ModelImg --> CamExpl["Model 2 & Explainability: Grad-CAM Heatmap Extraction"]
    end

    %% PIPELINE B: VIDEO
    TypeRouter -->|"Video Container"| PipeB["Pipeline B: Video Forensics"]
    subgraph PipelineB ["Pipeline B: Video Forensics"]
        PipeB --> VideoMeta["Codec, Container & Metadata Parsing"]
        VideoMeta --> SampleFrame["Configurable Sampling Engine (1–5 FPS)"]
        SampleFrame --> SceneDet["HSV Color Transition & Scene Change Detection"]
        SceneDet --> FrameClass["Frame-Level Spatial Feature Extraction"]
        FrameClass --> ModelTemporal["Model 3: Temporal Consistency Analysis (LSTM / Transformer)"]
        ModelTemporal --> TimeAnomaly["Timestamp-Level Suspicious Segment Localization"]
    end

    %% PIPELINE C: AUDIO
    TypeRouter -->|"Acoustic Stream"| PipeC["Pipeline C: Audio Forensics"]
    subgraph PipelineC ["Pipeline C: Audio Forensics"]
        PipeC --> AudioNorm["Resampling (16 kHz Mono) & Normalization"]
        AudioNorm --> MelSpec["STFT & Log-Mel Spectrogram Extraction"]
        MelSpec --> ModelAudio["Model 4: Synthetic Speech & Vocoder Artifact Classifier"]
        ModelAudio --> AudioEvidence["Spectral Anomaly & Waveform Evidence Generator"]
    end

    %% PIPELINE D: AUDIO-VIDEO SYNCHRONIZATION
    PipeB --> PipeD["Pipeline D: Cross-Modal Forensics"]
    PipeC --> PipeD
    subgraph PipelineD ["Pipeline D: Audio-Video Synchronization"]
        PipeD --> MouthTrack["Facial Landmark & Mouth Region Tracking"]
        PipeD --> PhonemeTrack["Speech Acoustic Feature Extraction"]
        MouthTrack & PhonemeTrack --> ModelSync["Model 5: Audio-Visual Discrepancy & Lip-Sync Verifier"]
    end

    %% PIPELINE E: MULTIMODAL FUSION
    CamExpl & TimeAnomaly & AudioEvidence & ModelSync --> PipeE["Pipeline E: Multimodal Evidence Fusion"]
    subgraph PipelineE ["Pipeline E: Fusion & Decision Intelligence"]
        PipeE --> Calibrator["Temperature Scaling & Confidence Calibration"]
        Calibrator --> LateFusion["Model 6: Calibrated Late Fusion & Missing-Modality Engine"]
        LateFusion --> Uncertainty["Epistemic & Aleatoric Uncertainty Estimation"]
        Uncertainty --> ReportGen["Forensic Report Generator (PDF / JSON / Audit Log)"]
    end
```

---

## 3. The 6 Forensic Machine Learning Models

1. **Model 1 — Binary Image Deepfake Classifier**:
   - Primary backbone: EfficientNet-B0 (5.3M parameters, high efficiency on CPU/edge) and Vision Transformer (ViT-tiny).
   - Target: Binary discrimination ($P(\text{FAKE} \mid \mathbf{x})$) on aligned facial crops and full-frame imagery.
2. **Model 2 — Facial Manipulation & Artifact Detector**:
   - Analyzes facial boundary blending seams, color disparity across color channels, and high-frequency texture discontinuities.
3. **Model 3 — Video Temporal Anomaly Model**:
   - Sequence model (Bi-directional LSTM / Temporal Transformer) trained on frame embedding trajectories to detect flickering, warping, and temporal inconsistencies.
4. **Model 4 — Audio Forensics & Synthetic Speech Detector**:
   - 2D CNN operating over Log-Mel Spectrograms (80 Mel bins) targeting vocoder artifacts, missing phase coherence, and synthetic acoustics.
5. **Model 5 — Lip-Sync & Viseme-Phoneme Verification**:
   - Measures cross-modal synchronization distance between mouth aperture velocities and speech energy envelopes.
6. **Model 6 — Multimodal Evidence Fusion Engine**:
   - Regularized logistic regression / late fusion engine trained on validation sets. Computes calibrated posterior probabilities and bounds uncertainty.
