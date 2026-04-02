"""PV panel defect detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


@dataclass
class PanelDetection:
    """A detected solar panel."""

    panel_id: int
    bbox: list[float]  # [x1, y1, x2, y2]
    confidence: float
    area: float = 0.0

    def __post_init__(self):
        if self.area == 0 and self.bbox:
            x1, y1, x2, y2 = self.bbox
            self.area = max(0, x2 - x1) * max(0, y2 - y1)


@dataclass
class DefectDetection:
    """A detected defect on a panel."""

    defect_id: int
    panel_id: int
    bbox: list[float]  # relative to panel crop
    defect_type: str
    confidence: float
    severity: float = 0.0  # 0-1 scale


@dataclass
class PanelInspectionResult:
    """Result of inspecting a single image."""

    panels: list[PanelDetection]
    defects: list[DefectDetection]
    image_size: tuple[int, int]

    @property
    def num_panels(self) -> int:
        return len(self.panels)

    @property
    def num_defects(self) -> int:
        return len(self.defects)

    @property
    def defective_panels(self) -> list[int]:
        return list({d.panel_id for d in self.defects})

    def defects_for_panel(self, panel_id: int) -> list[DefectDetection]:
        return [d for d in self.defects if d.panel_id == panel_id]


class PanelDefectDetector:
    """Solar panel defect detection using object detection.

    Two-stage approach:
    1. Detect solar panels in the image
    2. Detect defects within each panel region

    Uses YOLO for both stages, optionally with separate models
    for panels and defects.
    """

    DEFECT_TYPES = ["crack", "hotspot", "delamination", "soiling", "shading", "snail_trail"]

    def __init__(
        self,
        panel_model: str = "yolov8m",
        defect_model: Optional[str] = None,
        panel_confidence: float = 0.5,
        defect_confidence: float = 0.3,
        device: Optional[str] = None,
    ):
        self.panel_confidence = panel_confidence
        self.defect_confidence = defect_confidence
        self.device = device
        self._panel_model_name = panel_model
        self._defect_model_name = defect_model or panel_model
        self._panel_detector = None
        self._defect_detector = None

    def _get_panel_detector(self):
        if self._panel_detector is None:
            from neurovision.models.yolo_wrapper import YOLOWrapper

            self._panel_detector = YOLOWrapper(
                model_name=self._panel_model_name,
                confidence_threshold=self.panel_confidence,
                device=self.device,
            )
        return self._panel_detector

    def _get_defect_detector(self):
        if self._defect_detector is None:
            from neurovision.models.yolo_wrapper import YOLOWrapper

            self._defect_detector = YOLOWrapper(
                model_name=self._defect_model_name,
                confidence_threshold=self.defect_confidence,
                device=self.device,
            )
        return self._defect_detector

    def detect_panels(self, image: Image.Image) -> list[PanelDetection]:
        """Detect solar panels in an image.

        Args:
            image: Aerial/drone image of solar installation.

        Returns:
            List of detected panels.
        """
        detector = self._get_panel_detector()
        result = detector.detect(image)
        panels = []
        for i, det in enumerate(result.detections):
            panels.append(PanelDetection(
                panel_id=i,
                bbox=det.bbox,
                confidence=det.confidence,
            ))
        return panels

    def detect_defects(
        self,
        image: Image.Image,
        panels: Optional[list[PanelDetection]] = None,
    ) -> PanelInspectionResult:
        """Detect defects on solar panels.

        Args:
            image: Input image.
            panels: Pre-detected panels. If None, detects panels first.

        Returns:
            PanelInspectionResult with panels and defects.
        """
        if panels is None:
            panels = self.detect_panels(image)

        defect_detector = self._get_defect_detector()
        defects = []
        defect_id = 0

        for panel in panels:
            x1, y1, x2, y2 = [int(c) for c in panel.bbox]
            panel_crop = image.crop((max(0, x1), max(0, y1), x2, y2))

            if panel_crop.size[0] < 10 or panel_crop.size[1] < 10:
                continue

            result = defect_detector.detect(panel_crop)
            for det in result.detections:
                defect_type = self._classify_defect_type(det.class_name)
                severity = self._estimate_severity(det, panel)
                defects.append(DefectDetection(
                    defect_id=defect_id,
                    panel_id=panel.panel_id,
                    bbox=det.bbox,
                    defect_type=defect_type,
                    confidence=det.confidence,
                    severity=severity,
                ))
                defect_id += 1

        return PanelInspectionResult(
            panels=panels,
            defects=defects,
            image_size=image.size,
        )

    def _classify_defect_type(self, class_name: str) -> str:
        """Map detection class name to defect type."""
        class_lower = class_name.lower()
        for defect_type in self.DEFECT_TYPES:
            if defect_type in class_lower:
                return defect_type
        return "unknown"

    def _estimate_severity(
        self, detection, panel: PanelDetection
    ) -> float:
        """Estimate defect severity based on size relative to panel."""
        x1, y1, x2, y2 = detection.bbox
        defect_area = max(0, x2 - x1) * max(0, y2 - y1)
        if panel.area <= 0:
            return 0.5
        ratio = defect_area / panel.area
        return min(1.0, ratio * 10)  # Scale up small ratios
