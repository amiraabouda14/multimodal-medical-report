"""
Multimodal Medical Report Generation Package
Vision-language system for automatic diagnostic report generation
"""

__version__ = "0.1.0"
__author__ = "Medical AI Team"

from .models import BLIP2WithLoRA, LLaVAMedWithLoRA
from .data import MedicalDataset
from .inference import MedicalReportGenerator
from .training import Trainer

__all__ = [
    "BLIP2WithLoRA",
    "LLaVAMedWithLoRA",
    "MedicalDataset",
    "MedicalReportGenerator",
    "Trainer",
]
