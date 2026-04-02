"""Object detection module built on YOLO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from neurovision.models.yolo_wrapper import Detection, DetectionResult, YOLOWrapper


@dataclass
class ObjectInfo:
    """Rich object information combining detection with semantic attributes."""

    detection: Detection
    features: Optional[torch.Tensor] = None
    semantic_label: Optional[str] = None
    attributes: dict = None

    def __post_init__(self):
        if self.attributes is None:
            self.attributes = {}

    @property
    def bbox(self) -> list[float]:
        return self.detection.bbox

    @property
    def class_name(self) -> str:
        return self.detection.class_name

    @property
    def confidence(self) -> float:
        return self.detection.confidence


class ObjectDetector:
    """High-level object detector with semantic enrichment.

    Wraps YOLO detection with optional CLIP-based semantic classification
    and attribute extraction for richer scene understanding.
    """

    def __init__(
        self,
        yolo_model: str = "yolov8m",
        confidence_threshold: float = 0.5,
        enable_clip: bool = False,
        clip_model: str = "ViT-L/14",
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo = YOLOWrapper(
            model_name=yolo_model,
            confidence_threshold=confidence_threshold,
            device=self.device,
        )
        self.enable_clip = enable_clip
        self._clip = None
        self._clip_model = clip_model

    def _get_clip(self):
        if self._clip is None and self.enable_clip:
            from neurovision.models.clip_wrapper import CLIPWrapper

            self._clip = CLIPWrapper(model_name=self._clip_model, device=self.device)
        return self._clip

    def detect(
        self,
        image: Image.Image | np.ndarray | str | Path,
        confidence_threshold: Optional[float] = None,
        classes: Optional[list[int]] = None,
    ) -> DetectionResult:
        """Detect objects in an image.

        Args:
            image: Input image.
            confidence_threshold: Override default threshold.
            classes: Filter to specific YOLO class IDs.

        Returns:
            DetectionResult with detected objects.
        """
        return self.yolo.detect(image, confidence_threshold, classes)

    def detect_with_features(
        self,
        image: Image.Image,
        confidence_threshold: Optional[float] = None,
    ) -> list[ObjectInfo]:
        """Detect objects and extract CLIP features for each.

        Args:
            image: PIL input image.
            confidence_threshold: Override default threshold.

        Returns:
            List of ObjectInfo with features.
        """
        result = self.detect(image, confidence_threshold)
        objects = []
        for det in result.detections:
            features = None
            if self.enable_clip:
                x1, y1, x2, y2 = [int(c) for c in det.bbox]
                crop = image.crop((x1, y1, x2, y2))
                clip = self._get_clip()
                features = clip.encode_image([crop])[0]
            objects.append(ObjectInfo(detection=det, features=features))
        return objects

    def detect_and_classify(
        self,
        image: Image.Image,
        class_names: list[str],
        confidence_threshold: Optional[float] = None,
    ) -> list[ObjectInfo]:
        """Detect objects and reclassify using CLIP zero-shot.

        Useful when YOLO categories are too coarse and you need
        fine-grained classification.

        Args:
            image: PIL input image.
            class_names: Fine-grained class labels.
            confidence_threshold: Override default threshold.

        Returns:
            List of ObjectInfo with semantic labels.
        """
        result = self.detect(image, confidence_threshold)
        clip = self._get_clip()
        if clip is None:
            raise RuntimeError("CLIP not enabled. Set enable_clip=True.")

        objects = []
        for det in result.detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            crop = image.crop((x1, y1, x2, y2))
            probs, labels = clip.zero_shot_classify([crop], class_names)
            objects.append(ObjectInfo(
                detection=det,
                semantic_label=labels[0],
                attributes={"clip_probs": {n: float(p) for n, p in zip(class_names, probs[0])}},
            ))
        return objects
