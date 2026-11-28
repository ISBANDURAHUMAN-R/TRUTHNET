"""
TRUTHNET Audio Preprocessing Pipeline
Provides audio container validation, SHA-256 hashing, resampling,
waveform normalization, Log-Mel Spectrogram extraction, and MFCC generation.
"""

import os
import hashlib
import wave
from typing import Dict, Any, Tuple, Optional
import numpy as np
from scipy import signal
import torch

class AudioPreprocessingError(Exception):
    """Custom exception raised during audio preprocessing failures."""
    pass


class AudioPreprocessor:
    """
    Forensic audio preprocessor converting raw acoustic signals into
    calibrated Log-Mel Spectrograms and MFCC feature representations
    for synthetic voice and speech manipulation detection.
    """

    def __init__(
        self,
        target_sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80
    ):
        self.target_sample_rate = target_sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Computes the SHA-256 checksum of an input audio file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """
        Loads an audio file (e.g. WAV format). Converts multi-channel to mono,
        resamples to target_sample_rate if necessary, and normalizes amplitude.
        """
        if not os.path.exists(file_path):
            raise AudioPreprocessingError(f"Audio file not found: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise AudioPreprocessingError(f"Target audio file is empty: {file_path}")

        # Standard WAV loader via wave module
        try:
            with wave.open(file_path, 'rb') as wf:
                num_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                sample_rate = wf.getframerate()
                num_frames = wf.getnframes()
                raw_bytes = wf.readframes(num_frames)

            # Map raw bytes to float array [-1.0, 1.0]
            if sample_width == 2:  # 16-bit PCM
                data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif sample_width == 1:  # 8-bit unsigned PCM
                data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128) / 128.0
            elif sample_width == 4:  # 32-bit PCM
                data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise AudioPreprocessingError(f"Unsupported bit depth: {sample_width * 8}-bit")

            if num_channels > 1:
                # Average multi-channel audio to mono
                data = data.reshape(-1, num_channels).mean(axis=1)

            # Resample if sample rate does not match target
            if sample_rate != self.target_sample_rate:
                target_length = int(len(data) * self.target_sample_rate / sample_rate)
                data = signal.resample(data, target_length)
                sample_rate = self.target_sample_rate

            duration = round(len(data) / float(sample_rate), 2)

            meta = {
                "file_size": file_size,
                "sha256": self.compute_sha256(file_path),
                "original_sample_rate": sample_rate,
                "target_sample_rate": self.target_sample_rate,
                "channels": 1,
                "duration_seconds": duration,
                "samples": len(data)
            }
            return data, sample_rate, meta

        except wave.Error as err:
            raise AudioPreprocessingError(f"Failed to read WAV audio header: {err}")

    def compute_mel_spectrogram(self, audio_data: np.ndarray) -> np.ndarray:
        """
        Computes the Log-Mel Spectrogram of the audio signal using STFT
        and Triangular Mel-scale filterbanks.
        """
        # 1. Short-Time Fourier Transform (STFT)
        freqs, times, stft_matrix = signal.stft(
            audio_data,
            fs=self.target_sample_rate,
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            window='hann',
            boundary=None,
            padded=False
        )
        # Power spectrogram
        power_spec = np.abs(stft_matrix) ** 2

        # 2. Triangular Mel-scale filterbank
        mel_filters = self._build_mel_filterbank(
            num_filters=self.n_mels,
            fft_size=self.n_fft,
            sample_rate=self.target_sample_rate
        )

        # Apply Mel filterbank: (n_mels, time_frames)
        mel_spec = np.dot(mel_filters, power_spec)

        # 3. Log dynamic range compression (dB scale) with small epsilon
        log_mel_spec = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
        return log_mel_spec

    def _build_mel_filterbank(self, num_filters: int, fft_size: int, sample_rate: int) -> np.ndarray:
        """Constructs a triangular Mel filterbank matrix of shape (num_filters, fft_size // 2 + 1)."""
        def hz_to_mel(hz):
            return 2595.0 * np.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel):
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        low_freq_mel = 0.0
        high_freq_mel = hz_to_mel(sample_rate / 2.0)
        mel_points = np.linspace(low_freq_mel, high_freq_mel, num_filters + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((fft_size + 1) * hz_points / sample_rate).astype(int)

        num_bins = fft_size // 2 + 1
        filterbank = np.zeros((num_filters, num_bins))

        for m in range(1, num_filters + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]

            for k in range(f_m_minus, f_m):
                if f_m > f_m_minus:
                    filterbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
            for k in range(f_m, f_m_plus):
                if f_m_plus > f_m:
                    filterbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

        return filterbank

    def preprocess_audio(self, file_path: str) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Full audio forensic preprocessing pipeline:
        Loads audio -> validates -> extracts Log-Mel Spectrogram ->
        converts to standard PyTorch tensor of shape (1, 1, n_mels, time_frames).
        """
        audio_data, sr, meta = self.load_audio(file_path)
        log_mel = self.compute_mel_spectrogram(audio_data)

        # Standard z-score normalization across time/frequency
        mean = np.mean(log_mel)
        std = np.std(log_mel) + 1e-6
        norm_mel = (log_mel - mean) / std

        tensor = torch.tensor(norm_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        meta["spectrogram_shape"] = list(tensor.shape)
        return tensor, meta
