"""Tests for solar inspection modules."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neurovision.applications.solar_inspection.detector import (
    DefectDetection,
    PanelDetection,
    PanelInspectionResult,
)
from neurovision.applications.solar_inspection.report import ReportGenerator


@pytest.fixture
def dummy_image():
    return Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))


@pytest.fixture
def sample_inspection_result():
    """Create a sample inspection result for testing."""
    panels = [
        PanelDetection(panel_id=0, bbox=[10, 10, 100, 100], confidence=0.95),
        PanelDetection(panel_id=1, bbox=[110, 10, 200, 100], confidence=0.92),
        PanelDetection(panel_id=2, bbox=[210, 10, 300, 100], confidence=0.88),
    ]
    defects = [
        DefectDetection(
            defect_id=0, panel_id=0, bbox=[20, 20, 40, 40],
            defect_type="crack", confidence=0.85, severity=0.8,
        ),
        DefectDetection(
            defect_id=1, panel_id=0, bbox=[50, 50, 70, 70],
            defect_type="hotspot", confidence=0.75, severity=0.6,
        ),
        DefectDetection(
            defect_id=2, panel_id=1, bbox=[30, 30, 50, 50],
            defect_type="soiling", confidence=0.9, severity=0.3,
        ),
    ]
    return PanelInspectionResult(panels=panels, defects=defects, image_size=(640, 640))


class TestPanelDetection:
    def test_area(self):
        panel = PanelDetection(panel_id=0, bbox=[0, 0, 100, 50], confidence=0.9)
        assert panel.area == 5000

    def test_zero_area(self):
        panel = PanelDetection(panel_id=0, bbox=[0, 0, 0, 0], confidence=0.9)
        assert panel.area == 0


class TestPanelInspectionResult:
    def test_num_panels(self, sample_inspection_result):
        assert sample_inspection_result.num_panels == 3

    def test_num_defects(self, sample_inspection_result):
        assert sample_inspection_result.num_defects == 3

    def test_defective_panels(self, sample_inspection_result):
        defective = sample_inspection_result.defective_panels
        assert set(defective) == {0, 1}

    def test_defects_for_panel(self, sample_inspection_result):
        defects_0 = sample_inspection_result.defects_for_panel(0)
        assert len(defects_0) == 2
        defects_2 = sample_inspection_result.defects_for_panel(2)
        assert len(defects_2) == 0


class TestReportGenerator:
    def test_generate_json(self, sample_inspection_result):
        from neurovision.applications.solar_inspection.pipeline import InspectionFinding, InspectionResult
        from neurovision.applications.solar_inspection.classifier import ClassificationResult

        findings = [
            InspectionFinding(
                panel_id=0,
                defect_type="crack",
                severity="high",
                confidence=0.85,
                bbox=[20, 20, 40, 40],
                classification=ClassificationResult(
                    defect_type="crack",
                    confidence=0.85,
                    probabilities={"crack": 0.85, "hotspot": 0.1},
                    severity="high",
                ),
            ),
        ]
        result = InspectionResult(
            findings=findings,
            total_panels=3,
            defective_panels=1,
            detection_result=sample_inspection_result,
            summary={"site_name": "Test Site", "total_panels": 3, "defective_panels": 1,
                      "total_defects": 1, "defect_rate": 0.33},
        )

        gen = ReportGenerator()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            gen.generate(result, path, format="json")
            assert path.exists()
            data = json.loads(path.read_text())
            assert "summary" in data
            assert "findings" in data
            assert len(data["findings"]) == 1

    def test_generate_html(self, sample_inspection_result):
        from neurovision.applications.solar_inspection.pipeline import InspectionFinding, InspectionResult
        from neurovision.applications.solar_inspection.classifier import ClassificationResult

        findings = [
            InspectionFinding(
                panel_id=0,
                defect_type="crack",
                severity="high",
                confidence=0.85,
                bbox=[20, 20, 40, 40],
                classification=ClassificationResult(
                    defect_type="crack", confidence=0.85,
                    probabilities={"crack": 0.85}, severity="high",
                ),
            ),
        ]
        result = InspectionResult(
            findings=findings,
            total_panels=3,
            defective_panels=1,
            detection_result=sample_inspection_result,
            summary={"site_name": "Test Site", "total_panels": 3, "defective_panels": 1,
                      "total_defects": 1, "defect_rate": 0.33},
        )

        gen = ReportGenerator()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.html"
            gen.generate(result, path, format="html")
            assert path.exists()
            content = path.read_text()
            assert "Solar Panel Inspection Report" in content
            assert "Test Site" in content
            assert "crack" in content
