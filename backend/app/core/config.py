"""
TRUTHNET Web API Configuration
"""

import os
from dataclasses import dataclass

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@dataclass
class BackendConfig:
    project_name: str = "TRUTHNET Multimodal Forensics API"
    api_version: str = "1.0.0"
    repo_root: str = REPO_ROOT
    reports_root: str = os.path.join(REPO_ROOT, "reports", "web_runs")
    experiments_root: str = os.path.join(REPO_ROOT, "experiments")
    frontend_root: str = os.path.join(REPO_ROOT, "frontend")
    default_device: str = "cpu"


settings = BackendConfig()
