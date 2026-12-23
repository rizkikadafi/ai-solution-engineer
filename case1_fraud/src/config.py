"""Configuration for Case 1: Fraud Risk Prediction."""

from dataclasses import dataclass
from pathlib import Path
import os

CASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = CASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = CASE_DIR / "data" / "processed"
OUTPUTS_DIR = CASE_DIR / "outputs"


@dataclass(frozen=True)
class FraudConfig:
    """Centralized configuration for fraud training and batch inference."""

    random_seed: int = 42
    model_version: str = "fraud-v0.1.0"
    review_capacity: int = int(os.getenv("CASE1_REVIEW_CAPACITY", "50"))
    risk_threshold: float = 0.5
