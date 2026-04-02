"""General industrial anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class AnomalyResult:
    """Result of anomaly detection on an image."""

    is_anomalous: bool
    anomaly_score: float  # 0-1, higher = more anomalous
    anomaly_map: Optional[np.ndarray] = None  # (H, W) heatmap
    anomaly_type: Optional[str] = None


class FeatureExtractor(nn.Module):
    """Extract multi-scale features for anomaly detection."""

    def __init__(self, backbone: str = "resnet18"):
        super().__init__()
        import torchvision.models as models

        if backbone == "resnet18":
            resnet = models.resnet18(weights="DEFAULT")
        else:
            resnet = models.resnet50(weights="DEFAULT")

        self.layer1 = nn.Sequential(*list(resnet.children())[:5])
        self.layer2 = nn.Sequential(*list(resnet.children())[5:6])
        self.layer3 = nn.Sequential(*list(resnet.children())[6:7])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f1, f2, f3]


class AnomalyDetector:
    """Industrial anomaly detection using feature-based methods.

    Implements a simplified PatchCore-style approach:
    1. Extract features from a pretrained model
    2. Build a memory bank of normal features
    3. Detect anomalies by comparing to the memory bank

    Also supports CLIP-based anomaly detection for zero-shot scenarios.
    """

    def __init__(
        self,
        method: str = "feature_bank",
        backbone: str = "resnet18",
        anomaly_threshold: float = 0.5,
        device: Optional[str] = None,
    ):
        self.method = method
        self.anomaly_threshold = anomaly_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._feature_extractor: Optional[FeatureExtractor] = None
        self._backbone = backbone
        self._memory_bank: Optional[torch.Tensor] = None
        self._transform = None

    def _get_transform(self):
        if self._transform is None:
            from torchvision import transforms

            self._transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        return self._transform

    def _get_feature_extractor(self) -> FeatureExtractor:
        if self._feature_extractor is None:
            self._feature_extractor = FeatureExtractor(self._backbone)
            self._feature_extractor.eval()
            self._feature_extractor.to(self.device)
        return self._feature_extractor

    def fit(self, normal_images: list[Image.Image]) -> None:
        """Build memory bank from normal (defect-free) images.

        Args:
            normal_images: List of normal reference images.
        """
        extractor = self._get_feature_extractor()
        transform = self._get_transform()

        all_features = []
        for img in normal_images:
            tensor = transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = extractor(tensor)
            # Use layer 2 features (mid-level)
            feat = features[1]
            feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            all_features.append(feat)

        self._memory_bank = torch.cat(all_features, dim=0)

    def detect(self, image: Image.Image) -> AnomalyResult:
        """Detect anomalies in an image.

        Args:
            image: Input image to analyze.

        Returns:
            AnomalyResult with anomaly score and map.
        """
        if self.method == "feature_bank":
            return self._detect_feature_bank(image)
        elif self.method == "clip":
            return self._detect_clip(image)
        raise ValueError(f"Unknown method: {self.method}")

    def _detect_feature_bank(self, image: Image.Image) -> AnomalyResult:
        """Detect anomalies using feature memory bank."""
        extractor = self._get_feature_extractor()
        transform = self._get_transform()

        tensor = transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = extractor(tensor)

        feat = features[1]
        feat_pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)

        if self._memory_bank is not None:
            distances = torch.cdist(feat_pooled, self._memory_bank)
            min_dist = distances.min(dim=1).values.item()
            # Normalize to [0, 1]
            score = float(1.0 - torch.exp(torch.tensor(-min_dist)))
        else:
            score = 0.5  # No reference available

        # Generate anomaly map from feature distances
        feat_map = features[1][0]  # (C, H, W)
        anomaly_map = feat_map.norm(dim=0).cpu().numpy()
        anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min() + 1e-8)

        return AnomalyResult(
            is_anomalous=score > self.anomaly_threshold,
            anomaly_score=score,
            anomaly_map=anomaly_map,
        )

    def _detect_clip(self, image: Image.Image) -> AnomalyResult:
        """Detect anomalies using CLIP zero-shot."""
        from neurovision.models.clip_wrapper import CLIPWrapper

        clip = CLIPWrapper(device=self.device)
        prompts = ["a normal product", "a defective product with anomaly"]
        probs, labels = clip.zero_shot_classify([image], prompts)
        anomaly_prob = float(probs[0][1])

        return AnomalyResult(
            is_anomalous=anomaly_prob > self.anomaly_threshold,
            anomaly_score=anomaly_prob,
            anomaly_type="unknown" if anomaly_prob > self.anomaly_threshold else None,
        )
