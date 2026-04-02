"""Full solar inspection pipeline: drone → detect → classify → report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PIL import Image

from neurovision.applications.solar_inspection.classifier import (
    ClassificationResult,
    DefectClassifier,
)
from neurovision.applications.solar_inspection.detector import (
    PanelDefectDetector,
    PanelInspectionResult,
)
from neurovision.applications.solar_inspection.report import ReportGenerator
from neurovision.symbolic.rules import RuleEngine


@dataclass
class InspectionFinding:
    """A single inspection finding combining detection + classification."""

    panel_id: int
    defect_type: str
    severity: str
    confidence: float
    bbox: list[float]
    classification: ClassificationResult
    symbolic_flags: list[str] = field(default_factory=list)


@dataclass
class InspectionResult:
    """Complete result of a solar installation inspection."""

    findings: list[InspectionFinding]
    total_panels: int
    defective_panels: int
    detection_result: PanelInspectionResult
    summary: dict = field(default_factory=dict)

    @property
    def defect_rate(self) -> float:
        if self.total_panels == 0:
            return 0.0
        return self.defective_panels / self.total_panels

    @property
    def severity_distribution(self) -> dict[str, int]:
        dist: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
        for f in self.findings:
            dist[f.severity] = dist.get(f.severity, 0) + 1
        return dist


class SolarInspectionPipeline:
    """Complete solar panel inspection pipeline.

    Orchestrates the full workflow:
    1. Detect solar panels in drone imagery
    2. Identify defect regions on each panel
    3. Classify defect types (crack, hotspot, etc.)
    4. Apply symbolic reasoning for severity assessment
    5. Generate inspection report

    Integrates neural detection with symbolic reasoning rules
    for more reliable defect assessment.
    """

    def __init__(
        self,
        panel_model: str = "yolov8m",
        classifier_method: str = "clip",
        enable_symbolic: bool = True,
        device: Optional[str] = None,
    ):
        self.device = device
        self.detector = PanelDefectDetector(
            panel_model=panel_model, device=device
        )
        self.classifier = DefectClassifier(method=classifier_method, device=device)
        self.report_gen = ReportGenerator()
        self.enable_symbolic = enable_symbolic
        self._rule_engine: Optional[RuleEngine] = None

    def _get_rule_engine(self) -> RuleEngine:
        if self._rule_engine is None:
            self._rule_engine = RuleEngine()
            self._rule_engine.load_solar_inspection_rules()
        return self._rule_engine

    def inspect(
        self,
        image: Image.Image,
        site_name: str = "Solar Installation",
    ) -> InspectionResult:
        """Run full inspection on a single image.

        Args:
            image: Aerial/drone image of solar installation.
            site_name: Name of the installation site.

        Returns:
            InspectionResult with all findings.
        """
        # Stage 1: Detect panels and defects
        detection_result = self.detector.detect_defects(image)

        # Stage 2: Classify each defect
        findings = []
        for defect in detection_result.defects:
            # Get the panel crop region
            panel = next(
                (p for p in detection_result.panels if p.panel_id == defect.panel_id),
                None,
            )
            if panel is None:
                continue

            px1, py1, px2, py2 = [int(c) for c in panel.bbox]
            panel_crop = image.crop((max(0, px1), max(0, py1), px2, py2))

            # Classify the defect
            dx1, dy1, dx2, dy2 = [int(c) for c in defect.bbox]
            defect_crop = panel_crop.crop((
                max(0, dx1), max(0, dy1),
                min(panel_crop.width, dx2), min(panel_crop.height, dy2),
            ))

            if defect_crop.size[0] < 5 or defect_crop.size[1] < 5:
                continue

            classification = self.classifier.classify(defect_crop)

            # Stage 3: Symbolic reasoning
            symbolic_flags = []
            if self.enable_symbolic:
                symbolic_flags = self._apply_symbolic_reasoning(
                    defect.panel_id, classification, detection_result
                )

            findings.append(InspectionFinding(
                panel_id=defect.panel_id,
                defect_type=classification.defect_type,
                severity=classification.severity,
                confidence=classification.confidence,
                bbox=defect.bbox,
                classification=classification,
                symbolic_flags=symbolic_flags,
            ))

        defective_panel_ids = {f.panel_id for f in findings}

        result = InspectionResult(
            findings=findings,
            total_panels=detection_result.num_panels,
            defective_panels=len(defective_panel_ids),
            detection_result=detection_result,
            summary={
                "site_name": site_name,
                "total_panels": detection_result.num_panels,
                "defective_panels": len(defective_panel_ids),
                "total_defects": len(findings),
                "defect_rate": len(defective_panel_ids) / max(1, detection_result.num_panels),
            },
        )
        return result

    def inspect_batch(
        self,
        images: list[Image.Image],
        site_name: str = "Solar Installation",
    ) -> list[InspectionResult]:
        """Inspect multiple images."""
        return [self.inspect(img, site_name) for img in images]

    def inspect_and_report(
        self,
        image: Image.Image,
        output_path: str | Path,
        site_name: str = "Solar Installation",
        report_format: str = "html",
    ) -> InspectionResult:
        """Run inspection and generate a report.

        Args:
            image: Input image.
            output_path: Path to save the report.
            site_name: Installation site name.
            report_format: "html" or "json".

        Returns:
            InspectionResult.
        """
        result = self.inspect(image, site_name)
        self.report_gen.generate(result, output_path, format=report_format)
        return result

    def _apply_symbolic_reasoning(
        self,
        panel_id: int,
        classification: ClassificationResult,
        detection_result: PanelInspectionResult,
    ) -> list[str]:
        """Apply symbolic rules to flag additional concerns."""
        flags = []
        rule_engine = self._get_rule_engine()
        panel_name = f"panel_{panel_id}"

        # Assert facts about this panel's defects
        rule_engine.reasoner.add_fact("has_defect", panel_name, classification.defect_type)

        if classification.severity in ("high", "critical"):
            rule_engine.reasoner.add_fact("large_defect", panel_name)

        # Count defects for this panel
        panel_defects = detection_result.defects_for_panel(panel_id)
        if len(panel_defects) >= 3:
            rule_engine.reasoner.add_fact("defect_count_high", panel_name)

        # Run inference
        new_facts = rule_engine.infer_all()

        for fact in new_facts:
            if panel_name in fact.args:
                flags.append(str(fact))

        return flags
