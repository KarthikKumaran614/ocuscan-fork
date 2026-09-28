"""
OcuScan Segmentation Engine Package.
Includes vessel segmentation (Attention U-Net / Frangi),
Optic Disc/Cup segmentation (DeepLabV3+ / Classical),
and Multi-Lesion Detection (MAs, HEs, EXs, CWS).
"""

from .preprocessing import RetinalPreprocessor
from .vessel_segmentor import VesselSegmentor
from .optic_disc_segmentor import OpticDiscSegmentor
from .lesion_detector import LesionDetector

__all__ = [
    "RetinalPreprocessor",
    "VesselSegmentor",
    "OpticDiscSegmentor",
    "LesionDetector"
]
