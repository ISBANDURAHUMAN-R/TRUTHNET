# TRUTHNET — Dataset Engineering & Storage Guide

## 1. Storage Feasibility & Hardware Constraints

### Host Hardware Profile
- **Host CPU**: Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz (2 Cores, 4 Threads)
- **Host RAM**: 8.0 GB RAM
- **Storage Availability**: ~89.3 GB free on Drive `D:\`

### Full Academic Dataset Storage Requirements
| Dataset | Modality | Raw Size | Uncompressed Video Frames | Feasibility on Host |
| :--- | :--- | :---: | :---: | :--- |
| **FaceForensics++** | Video / Image | ~80 GB (c23) / ~500 GB (raw) | > 1.2 TB | Exceeds single-drive capacity |
| **Celeb-DF (v2)** | Video | ~35 GB | ~180 GB | Feasible in compressed form |
| **DFDC (Kaggle/AWS)**| Video / Audio | ~470 GB | > 2.0 TB | Exceeds single-drive capacity |
| **FakeAVCeleb** | Multimodal (Video+Audio) | ~30 GB | ~120 GB | Feasible in compressed form |
| **ASVspoof 2019/2021** | Audio | ~15 GB | ~25 GB | Feasible |

### Recommended Curated Research Strategy (Local Benchmark)
To enable scientific reproducibility without depleting host disk storage, TRUTHNET employs a **Curated Representative Forensic Benchmark**:
- **Image Benchmark Subset**: 5,000 real / 5,000 fake paired face crops (~2.5 GB).
- **Video Benchmark Subset**: 100 authentic videos, 100 deepfake videos sampled at 2 FPS (~8.0 GB).
- **Audio Benchmark Subset**: 1,000 genuine utterances, 1,000 TTS/voice-converted utterances (~1.5 GB).
- **Total Local Storage Footprint**: **~12.0 GB**, well within the 89.3 GB budget.

---

## 2. Directory Layout (Strictly Outside Git)

All datasets and extracted binary frames are isolated in the root `data/` directory, which is excluded from source control:

```text
truthnet/
└── data/
    ├── raw/
    │   ├── faceforensics/
    │   ├── celeb_df/
    │   └── asvspoof/
    ├── processed/
    │   ├── face_crops_224x224/
    │   ├── audio_spectrograms_80mel/
    │   └── video_frames_2fps/
    └── manifests/
        ├── benchmark_manifest.json
        ├── train_split.json
        ├── val_split.json
        └── test_split.json
```

---

## 3. Dataset Acquisition Procedures & Access Links

1. **FaceForensics++**:
   - Access URL: [https://github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics)
   - Requires academic agreement submission via their official Google Form.
2. **Celeb-DF (v2)**:
   - Access URL: [https://github.com/yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics)
   - Available upon requesting download script from authors.
3. **FakeAVCeleb**:
   - Access URL: [https://github.com/DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb)
   - Multimodal deepfake dataset featuring synthetic speech and visual face replacement.
4. **ASVspoof 2019/2021**:
   - Access URL: [https://www.asvspoof.org/](https://www.asvspoof.org/)
   - Open academic evaluation benchmark for synthetic and spoofed speech detection.

---

## 4. Subject-Disjoint Partitioning Policy
TRUTHNET enforces a zero-identity-leakage rule:
- All samples derived from a specific person / video ID are constrained entirely to one set (`train`, `val`, or `test`).
- Identity overlap between training and testing splits is strictly forbidden to prevent models from memorizing facial identity rather than manipulation artifacts.
