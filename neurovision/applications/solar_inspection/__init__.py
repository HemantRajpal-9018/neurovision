"""Solar panel inspection: detection, classification, and reporting."""

from neurovision.applications.solar_inspection.detector import PanelDefectDetector
from neurovision.applications.solar_inspection.classifier import DefectClassifier
from neurovision.applications.solar_inspection.pipeline import SolarInspectionPipeline
from neurovision.applications.solar_inspection.report import ReportGenerator

__all__ = [
    "PanelDefectDetector",
    "DefectClassifier",
    "SolarInspectionPipeline",
    "ReportGenerator",
]
