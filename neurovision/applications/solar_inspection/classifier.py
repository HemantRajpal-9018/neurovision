"""Defect type classifier for solar panel inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class ClassificationResult:
    """Result of defect classification."""

    defect_type: str
    confidence: float
    probabilities: dict[str, float]
    severity: str  # "low", "medium", "high", "critical"


class DefectClassifier:
    """Classifies solar panel defects into specific types.

    Uses either a fine-tuned CNN or CLIP zero-shot classification
    to categorize detected defects.
    """

    DEFECT_CLASSES = [
        "crack",
        "hotspot",
        "delamination",
        "soiling",
        "shading",
        "snail_trail",
    ]

    SEVERITY_THRESHOLDS = {
        "low": 0.3,
        "medium": 0.6,
        "high": 0.8,
        "critical": 0.95,
    }

    def __init__(
        self,
        method: str = "clip",
        model_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.method = method
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clip = None
        self._model = None

    def _get_clip(self):
        if self._clip is None:
            from neurovision.models.clip_wrapper import CLIPWrapper

            self._clip = CLIPWrapper(device=self.device)
        return self._clip

    def classify(self, image: Image.Image) -> ClassificationResult:
        """Classify a defect image.

        Args:
            image: Cropped image of the defect region.

        Returns:
            ClassificationResult with defect type and severity.
        """
        if self.method == "clip":
            return self._classify_clip(image)
        elif self.method == "cnn":
            return self._classify_cnn(image)
        raise ValueError(f"Unknown method: {self.method}")

    def classify_batch(self, images: list[Image.Image]) -> list[ClassificationResult]:
        """Classify multiple defect images."""
        return [self.classify(img) for img in images]

    def _classify_clip(self, image: Image.Image) -> ClassificationResult:
        """Classify using CLIP zero-shot."""
        clip = self._get_clip()
        prompts = [
            f"a solar panel with a {defect} defect"
            for defect in self.DEFECT_CLASSES
        ]
        probs, labels = clip.zero_shot_classify([image], self.DEFECT_CLASSES,
                                                  prompt_template="a solar panel with {} defect")
        prob_dict = {
            name: float(prob)
            for name, prob in zip(self.DEFECT_CLASSES, probs[0])
        }
        best_class = labels[0]
        best_conf = prob_dict[best_class]
        severity = self._estimate_severity(best_conf, best_class)

        return ClassificationResult(
            defect_type=best_class,
            confidence=best_conf,
            probabilities=prob_dict,
            severity=severity,
        )

    def _classify_cnn(self, image: Image.Image) -> ClassificationResult:
        """Classify using a fine-tuned CNN."""
        if self._model is None:
            self._model = self._build_cnn()
            if self.model_path:
                state_dict = torch.load(self.model_path, map_location=self.device)
                self._model.load_state_dict(state_dict)
            self._model.eval()
            self._model.to(self.device)

        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = F.softmax(logits, dim=-1)[0]

        prob_dict = {name: float(probs[i]) for i, name in enumerate(self.DEFECT_CLASSES)}
        best_idx = probs.argmax().item()
        best_class = self.DEFECT_CLASSES[best_idx]
        best_conf = float(probs[best_idx])
        severity = self._estimate_severity(best_conf, best_class)

        return ClassificationResult(
            defect_type=best_class,
            confidence=best_conf,
            probabilities=prob_dict,
            severity=severity,
        )

    def _build_cnn(self) -> nn.Module:
        """Build a simple defect classification CNN."""
        import torchvision.models as models

        model = models.resnet50(weights="DEFAULT")
        model.fc = nn.Linear(2048, len(self.DEFECT_CLASSES))
        return model

    def _estimate_severity(self, confidence: float, defect_type: str) -> str:
        """Estimate severity based on defect type and confidence."""
        # Some defects are inherently more severe
        severity_multiplier = {
            "crack": 1.3,
            "hotspot": 1.2,
            "delamination": 1.4,
            "soiling": 0.6,
            "shading": 0.5,
            "snail_trail": 0.8,
        }
        adjusted = confidence * severity_multiplier.get(defect_type, 1.0)
        for level in ["critical", "high", "medium", "low"]:
            if adjusted >= self.SEVERITY_THRESHOLDS[level]:
                return level
        return "low"
