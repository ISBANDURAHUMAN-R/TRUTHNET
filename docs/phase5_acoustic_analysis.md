# TRUTHNET Phase 5 — Acoustic & Spectral Analysis

## 1. Acoustic Features (`feature_extractor.py`)
- **Time-Domain**: RMS amplitude, peak amplitude, crest factor, zero-crossing rate.
- **Frequency-Domain**: STFT (`n_fft=1024`, `hop_length=256`, Hann window), spectral centroid (Hz), spectral bandwidth (Hz), 85% spectral rolloff (Hz), spectral flatness, spectral flux, and high-frequency energy ratio ($\ge 0.75 \times \text{Nyquist}$).
- **Speech-Oriented**: 80-band Log-Mel Spectrogram (dB), 13 MFCCs (`scipy.fftpack.dct`), delta MFCCs, and delta-delta MFCCs.

## 2. Spectral & Temporal Indicators (`spectral_analysis.py`, `temporal_analysis.py`)
- Flags bandwidth-limited upper bands (`high_freq_energy_ratio < 0.01`) and abrupt adjacent-segment spectral centroid jumps (`relative_centroid_jump >= 0.35`).
- **False-Positive Limitations**: Telephony codecs, MP3/AAC compression, low-pass microphones, natural speaker pauses, and room acoustics produce similar signatures. All thresholds are explicitly tagged `"threshold_type": "heuristic"`.
