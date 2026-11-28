"""
TRUTHNET Phase 4 — Pipeline Entry Point
"""

from ml.video_forensics.forensic_analyzer import VideoForensicAnalyzer

VideoForensicsPipeline = VideoForensicAnalyzer

__all__ = ["VideoForensicAnalyzer", "VideoForensicsPipeline"]
