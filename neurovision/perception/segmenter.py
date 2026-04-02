"""Semantic segmentation module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class SegmentationOutput:
    """Output from semantic segmentation."""

    masks: np.ndarray  # (num_classes, H, W) or (H, W) label map
    class_names: list[str]
    confidences: Optional[np.ndarray] = None  # (num_classes, H, W) probabilities

    @property
    def label_map(self) -> np.ndarray:
        """Get pixel-wise label map (H, W)."""
        if self.masks.ndim == 2:
            return self.masks
        return self.masks.argmax(axis=0)

    def get_class_mask(self, class_name: str) -> Optional[np.ndarray]:
        """Get binary mask for a specific class."""
        if class_name not in self.class_names:
            return None
        idx = self.class_names.index(class_name)
        if self.masks.ndim == 2:
            return (self.masks == idx).astype(np.uint8)
        return self.masks[idx]


class SemanticSegmenter:
    """Semantic segmentation using SAM or DeepLab-style models.

    Combines SAM's mask generation with CLIP-based labeling for
    open-vocabulary semantic segmentation.
    """

    def __init__(
        self,
        method: str = "clip_sam",
        device: Optional[str] = None,
    ):
        self.method = method
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._sam = None
        self._clip = None

    def _get_sam(self):
        if self._sam is None:
            from neurovision.models.sam_wrapper import SAMWrapper

            self._sam = SAMWrapper(device=self.device)
        return self._sam

    def _get_clip(self):
        if self._clip is None:
            from neurovision.models.clip_wrapper import CLIPWrapper

            self._clip = CLIPWrapper(device=self.device)
        return self._clip

    def segment(
        self,
        image: Image.Image,
        class_names: Optional[list[str]] = None,
    ) -> SegmentationOutput:
        """Segment an image into semantic regions.

        For open-vocabulary segmentation, provide class_names to label
        each segment using CLIP similarity.

        Args:
            image: PIL input image.
            class_names: Optional class labels for open-vocab segmentation.

        Returns:
            SegmentationOutput with masks and labels.
        """
        if self.method == "clip_sam":
            return self._segment_clip_sam(image, class_names or [])
        raise ValueError(f"Unknown method: {self.method}")

    def _segment_clip_sam(
        self, image: Image.Image, class_names: list[str]
    ) -> SegmentationOutput:
        """SAM segmentation + CLIP labeling."""
        sam = self._get_sam()
        seg_result = sam.segment_automatic(image)

        if not class_names:
            class_names = [f"region_{i}" for i in range(seg_result.num_masks)]
            masks = np.stack([m.mask.astype(np.float32) for m in seg_result.masks])
            return SegmentationOutput(masks=masks, class_names=class_names)

        clip = self._get_clip()
        img_array = np.array(image)
        label_map = np.zeros(seg_result.image_size, dtype=np.int32)

        for mask_obj in seg_result.masks:
            ys, xs = np.where(mask_obj.mask)
            if len(ys) == 0:
                continue
            y1, y2 = ys.min(), ys.max()
            x1, x2 = xs.min(), xs.max()
            crop = image.crop((x1, y1, x2 + 1, y2 + 1))
            probs, labels = clip.zero_shot_classify([crop], class_names)
            class_idx = class_names.index(labels[0])
            label_map[mask_obj.mask > 0] = class_idx

        return SegmentationOutput(masks=label_map, class_names=class_names)

    def segment_with_boxes(
        self,
        image: Image.Image,
        boxes: list[list[float]],
    ) -> list[np.ndarray]:
        """Segment specific regions given bounding boxes.

        Args:
            image: PIL input image.
            boxes: List of [x1, y1, x2, y2] bounding boxes.

        Returns:
            List of binary masks, one per box.
        """
        sam = self._get_sam()
        sam.set_image(image)
        masks = []
        for box in boxes:
            result = sam.segment_box(box)
            if result.masks:
                masks.append(result.masks[0].mask)
            else:
                h, w = np.array(image).shape[:2]
                masks.append(np.zeros((h, w), dtype=np.uint8))
        return masks
