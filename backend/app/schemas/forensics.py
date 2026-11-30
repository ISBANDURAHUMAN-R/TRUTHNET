"""
TRUTHNET Backend Pydantic Schemas
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    project: str
    version: str


class CapabilitiesResponse(BaseModel):
    python_version: str
    torch_version: str
    cuda_available: bool
    device: str
    optional_dependencies: Dict[str, bool]
    discovered_checkpoints: List[str]
    implemented_phases: List[str]


class RunSummary(BaseModel):
    run_id: str
    timestamp_utc: Optional[str] = None
    input_mode: Optional[str] = None
    decision: Optional[str] = None
    inference_status: Optional[str] = None
    report_sha256: Optional[str] = None
    modality_availability: Dict[str, str] = {}
