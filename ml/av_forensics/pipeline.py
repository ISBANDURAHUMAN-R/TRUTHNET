"""
TRUTHNET Phase 6 — Audio-Video Forensics Pipeline Entry Point
"""

from ml.av_forensics.forensic_analyzer import AVForensicAnalyzer

AVForensicsPipeline = AVForensicAnalyzer

__all__ = ["AVForensicAnalyzer", "AVForensicsPipeline"]
