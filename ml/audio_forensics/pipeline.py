"""
TRUTHNET Phase 5 — Audio Forensics Pipeline Entry Point
"""

from ml.audio_forensics.forensic_analyzer import AudioForensicAnalyzer

AudioForensicsPipeline = AudioForensicAnalyzer

__all__ = ["AudioForensicAnalyzer", "AudioForensicsPipeline"]
