"""YOLO model wrapper for object detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image


@dataclass
class Detection:
    """A single detected object."""

    bbox: list[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class DetectionResult:
    """Result of object detection on an image."""

    detections: list[Detection]
    image_size: tuple[int, int]  # (width, height)

    @property
    def num_detections(self) -> int:
        return len(self.detections)

    def filter_by_confidence(self, threshold: float) -> DetectionResult:
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return DetectionResult(detections=filtered, image_size=self.image_size)

    def filter_by_class(self, class_names: list[str]) -> DetectionResult:
        filtered = [d for d in self.detections if d.class_name in class_names]
        return DetectionResult(detections=filtered, image_size=self.image_size)

    def to_numpy(self) -> np.ndarray:
        """Convert detections to numpy array (N, 6): [x1, y1, x2, y2, conf, class_id]."""
        if not self.detections:
            return np.zeros((0, 6))
        rows = [
            d.bbox + [d.confidence, d.class_id] for d in self.detections
        ]
        return np.array(rows)


class YOLOWrapper:
    """Wrapper around Ultralytics YOLO for object detection.

    Provides a clean interface for inference, with structured output
    and filtering capabilities.
    """

    AVAILABLE_MODELS = [
        "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
        "yolov9c", "yolov9e",
    ]

    def __init__(
        self,
        model_name: str = "yolov8m",
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        device: Optional[str] = None,
        custom_weights: Optional[str | Path] = None,
    ):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.custom_weights = custom_weights
        self._model = None

    def _ensure_loaded(self) -> None:
        """Lazy-load the YOLO model."""
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO

            weights = str(self.custom_weights) if self.custom_weights else f"{self.model_name}.pt"
            self._model = YOLO(weights)
        except ImportError:
            raise ImportError("Install ultralytics: `pip install ultralytics`")

    @property
    def class_names(self) -> dict[int, str]:
        """Return class name mapping."""
        self._ensure_loaded()
        return self._model.names

    def detect(
        self,
        image: Image.Image | np.ndarray | str | Path,
        confidence_threshold: Optional[float] = None,
        classes: Optional[list[int]] = None,
    ) -> DetectionResult:
        """Run object detection on a single image.

        Args:
            image: PIL image, numpy array, or path to image.
            confidence_threshold: Override default confidence threshold.
            classes: Filter to specific class IDs.

        Returns:
            DetectionResult with all detections.
        """
        self._ensure_loaded()
        conf = confidence_threshold or self.confidence_threshold
        results = self._model(
            image,
            conf=conf,
            iou=self.nms_threshold,
            device=self.device,
            classes=classes,
            verbose=False,
        )
        result = results[0]
        if isinstance(image, (str, Path)):
            img = Image.open(image)
            image_size = img.size
        elif isinstance(image, Image.Image):
            image_size = image.size
        else:
            image_size = (image.shape[1], image.shape[0])

        detections = []
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                xyxy = box.xyxy[0].cpu().tolist()
                conf_val = float(box.conf[0].cpu())
                cls_id = int(box.cls[0].cpu())
                cls_name = self._model.names.get(cls_id, str(cls_id))
                detections.append(Detection(
                    bbox=xyxy,
                    confidence=conf_val,
                    class_id=cls_id,
                    class_name=cls_name,
                ))

        return DetectionResult(detections=detections, image_size=image_size)

    def detect_batch(
        self,
        images: list[Image.Image | np.ndarray | str | Path],
        confidence_threshold: Optional[float] = None,
    ) -> list[DetectionResult]:
        """Run detection on multiple images.

        Args:
            images: List of images.
            confidence_threshold: Override default confidence threshold.

        Returns:
            List of DetectionResult objects.
        """
        return [self.detect(img, confidence_threshold) for img in images]

    def train(
        self,
        data_yaml: str | Path,
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 16,
        **kwargs,
    ) -> dict:
        """Fine-tune the model on custom data.

        Args:
            data_yaml: Path to YOLO data config.
            epochs: Training epochs.
            imgsz: Input image size.
            batch: Batch size.

        Returns:
            Training results dict.
        """
        self._ensure_loaded()
        results = self._model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            **kwargs,
        )
        return results
