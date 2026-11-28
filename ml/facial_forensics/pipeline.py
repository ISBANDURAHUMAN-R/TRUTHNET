"""
TRUTHNET Phase 3 — Pipeline Entry Point
Provides the primary Python API for Phase 3 facial forensics & explainability.
"""

from ml.facial_forensics.forensic_analyzer import FacialForensicAnalyzer

# Preserve clean alias for callers importing FacialForensicsPipeline
FacialForensicsPipeline = FacialForensicAnalyzer

__all__ = ["FacialForensicAnalyzer", "FacialForensicsPipeline"]
