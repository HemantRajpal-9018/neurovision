"""Manufacturing quality control module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

from neurovision.applications.industrial.anomaly_detector import AnomalyDetector, AnomalyResult


@dataclass
class QualityAssessment:
    """Quality assessment result for a manufactured item."""

    item_id: str
    passed: bool
    overall_score: float  # 0-1, higher = better quality
    anomaly_result: AnomalyResult
    defect_categories: list[str] = field(default_factory=list)
    measurements: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class BatchResult:
    """Quality control result for a batch of items."""

    assessments: list[QualityAssessment]
    pass_rate: float
    total_items: int
    passed_items: int
    failed_items: int
    common_defects: dict[str, int] = field(default_factory=dict)


class QualityController:
    """Manufacturing quality control using visual inspection.

    Combines anomaly detection with domain-specific quality rules
    for automated manufacturing QC.
    """

    def __init__(
        self,
        anomaly_threshold: float = 0.5,
        quality_threshold: float = 0.7,
        device: Optional[str] = None,
    ):
        self.anomaly_threshold = anomaly_threshold
        self.quality_threshold = quality_threshold
        self.detector = AnomalyDetector(
            anomaly_threshold=anomaly_threshold, device=device
        )
        self._reference_images: list[Image.Image] = []
        self._quality_rules: list[dict] = []

    def set_reference(self, normal_images: list[Image.Image]) -> None:
        """Set reference images of good quality items.

        Args:
            normal_images: List of normal/good quality reference images.
        """
        self._reference_images = normal_images
        self.detector.fit(normal_images)

    def add_quality_rule(
        self,
        name: str,
        check_fn: str,
        threshold: float,
        description: str = "",
    ) -> None:
        """Add a quality check rule.

        Args:
            name: Rule name.
            check_fn: Check type: "anomaly_score", "brightness", "contrast".
            threshold: Threshold for the check.
            description: Human-readable description.
        """
        self._quality_rules.append({
            "name": name,
            "check_fn": check_fn,
            "threshold": threshold,
            "description": description,
        })

    def inspect(
        self,
        image: Image.Image,
        item_id: str = "unknown",
    ) -> QualityAssessment:
        """Inspect a single item.

        Args:
            image: Image of the manufactured item.
            item_id: Identifier for the item.

        Returns:
            QualityAssessment with pass/fail and details.
        """
        anomaly_result = self.detector.detect(image)

        notes = []
        defect_categories = []
        measurements = {"anomaly_score": anomaly_result.anomaly_score}

        # Apply quality rules
        img_array = np.array(image).astype(np.float32)
        if img_array.max() > 1:
            img_array = img_array / 255.0

        for rule in self._quality_rules:
            if rule["check_fn"] == "anomaly_score":
                if anomaly_result.anomaly_score > rule["threshold"]:
                    defect_categories.append(rule["name"])
                    notes.append(f"Failed: {rule['description']}")
            elif rule["check_fn"] == "brightness":
                brightness = img_array.mean()
                measurements["brightness"] = float(brightness)
                if brightness < rule["threshold"]:
                    defect_categories.append("low_brightness")
                    notes.append(f"Low brightness: {brightness:.3f}")
            elif rule["check_fn"] == "contrast":
                contrast = img_array.std()
                measurements["contrast"] = float(contrast)
                if contrast < rule["threshold"]:
                    defect_categories.append("low_contrast")
                    notes.append(f"Low contrast: {contrast:.3f}")

        # Overall quality score
        quality_score = 1.0 - anomaly_result.anomaly_score
        passed = quality_score >= self.quality_threshold and not anomaly_result.is_anomalous

        return QualityAssessment(
            item_id=item_id,
            passed=passed,
            overall_score=quality_score,
            anomaly_result=anomaly_result,
            defect_categories=defect_categories,
            measurements=measurements,
            notes=notes,
        )

    def inspect_batch(
        self,
        images: list[Image.Image],
        item_ids: Optional[list[str]] = None,
    ) -> BatchResult:
        """Inspect a batch of items.

        Args:
            images: List of item images.
            item_ids: Optional item identifiers.

        Returns:
            BatchResult with pass rate and defect summary.
        """
        if item_ids is None:
            item_ids = [f"item_{i}" for i in range(len(images))]

        assessments = [
            self.inspect(img, item_id)
            for img, item_id in zip(images, item_ids)
        ]

        passed = sum(1 for a in assessments if a.passed)
        defect_counts: dict[str, int] = {}
        for a in assessments:
            for cat in a.defect_categories:
                defect_counts[cat] = defect_counts.get(cat, 0) + 1

        return BatchResult(
            assessments=assessments,
            pass_rate=passed / max(1, len(assessments)),
            total_items=len(assessments),
            passed_items=passed,
            failed_items=len(assessments) - passed,
            common_defects=defect_counts,
        )
