"""SAM (Segment Anything Model) wrapper for image segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image


@dataclass
class SegmentationMask:
    """A single segmentation mask."""

    mask: np.ndarray  # (H, W) binary mask
    score: float
    area: int
    bbox: list[float]  # [x1, y1, x2, y2]
    stability_score: float = 0.0

    @property
    def centroid(self) -> tuple[float, float]:
        ys, xs = np.where(self.mask)
        if len(ys) == 0:
            return (0.0, 0.0)
        return (float(xs.mean()), float(ys.mean()))


@dataclass
class SegmentationResult:
    """Result of segmentation on an image."""

    masks: list[SegmentationMask]
    image_size: tuple[int, int]  # (height, width)

    @property
    def num_masks(self) -> int:
        return len(self.masks)

    def filter_by_area(self, min_area: int = 0, max_area: int = int(1e8)) -> SegmentationResult:
        filtered = [m for m in self.masks if min_area <= m.area <= max_area]
        return SegmentationResult(masks=filtered, image_size=self.image_size)

    def get_combined_mask(self) -> np.ndarray:
        """Combine all masks into a single labeled mask."""
        combined = np.zeros(self.image_size, dtype=np.int32)
        for i, m in enumerate(self.masks, 1):
            combined[m.mask > 0] = i
        return combined


class SAMWrapper:
    """Wrapper around Meta's Segment Anything Model.

    Supports point prompts, box prompts, and automatic mask generation.
    """

    AVAILABLE_MODELS = [
        "vit_h",  # ViT-Huge (default, best quality)
        "vit_l",  # ViT-Large
        "vit_b",  # ViT-Base (fastest)
    ]

    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: Optional[str | Path] = None,
        device: Optional[str] = None,
    ):
        self.model_type = model_type
        self.checkpoint_path = checkpoint_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._sam = None
        self._predictor = None
        self._generator = None

    def _ensure_loaded(self) -> None:
        """Lazy-load SAM model."""
        if self._sam is not None:
            return
        try:
            from segment_anything import (
                SamAutomaticMaskGenerator,
                SamPredictor,
                sam_model_registry,
            )

            if self.checkpoint_path is None:
                raise ValueError(
                    f"SAM checkpoint required. Download from: "
                    f"https://github.com/facebookresearch/segment-anything#model-checkpoints"
                )
            self._sam = sam_model_registry[self.model_type](
                checkpoint=str(self.checkpoint_path)
            )
            self._sam.to(self.device)
            self._predictor = SamPredictor(self._sam)
            self._generator = SamAutomaticMaskGenerator(self._sam)
        except ImportError:
            raise ImportError(
                "Install SAM: `pip install git+https://github.com/facebookresearch/segment-anything.git`"
            )

    def set_image(self, image: Image.Image | np.ndarray) -> None:
        """Set the image for interactive segmentation.

        Args:
            image: PIL image or numpy array (H, W, 3) in RGB.
        """
        self._ensure_loaded()
        if isinstance(image, Image.Image):
            image = np.array(image)
        self._predictor.set_image(image)

    def segment_points(
        self,
        points: np.ndarray,
        labels: np.ndarray,
        multimask_output: bool = True,
    ) -> SegmentationResult:
        """Segment using point prompts.

        Args:
            points: (N, 2) array of (x, y) coordinates.
            labels: (N,) array of labels (1=foreground, 0=background).
            multimask_output: Return multiple mask candidates.

        Returns:
            SegmentationResult with predicted masks.
        """
        self._ensure_loaded()
        masks, scores, _ = self._predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=multimask_output,
        )
        return self._build_result(masks, scores)

    def segment_box(
        self,
        box: list[float] | np.ndarray,
        multimask_output: bool = False,
    ) -> SegmentationResult:
        """Segment using a bounding box prompt.

        Args:
            box: [x1, y1, x2, y2] bounding box.
            multimask_output: Return multiple mask candidates.

        Returns:
            SegmentationResult with predicted masks.
        """
        self._ensure_loaded()
        box_arr = np.array(box)
        masks, scores, _ = self._predictor.predict(
            box=box_arr,
            multimask_output=multimask_output,
        )
        return self._build_result(masks, scores)

    def segment_automatic(
        self,
        image: Image.Image | np.ndarray,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.86,
        stability_score_thresh: float = 0.92,
        min_mask_region_area: int = 100,
    ) -> SegmentationResult:
        """Automatically segment all objects in an image.

        Args:
            image: PIL image or numpy array.
            points_per_side: Grid density for automatic prompting.
            pred_iou_thresh: IoU threshold for filtering masks.
            stability_score_thresh: Stability threshold.
            min_mask_region_area: Minimum mask area in pixels.

        Returns:
            SegmentationResult with all detected masks.
        """
        self._ensure_loaded()
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image

        from segment_anything import SamAutomaticMaskGenerator

        generator = SamAutomaticMaskGenerator(
            model=self._sam,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
        )
        raw_masks = generator.generate(image_np)

        masks = []
        for m in raw_masks:
            masks.append(SegmentationMask(
                mask=m["segmentation"],
                score=m["predicted_iou"],
                area=m["area"],
                bbox=m["bbox"],
                stability_score=m["stability_score"],
            ))

        masks.sort(key=lambda x: x.area, reverse=True)
        h, w = image_np.shape[:2]
        return SegmentationResult(masks=masks, image_size=(h, w))

    def _build_result(
        self, masks: np.ndarray, scores: np.ndarray
    ) -> SegmentationResult:
        """Convert raw SAM output to SegmentationResult."""
        result_masks = []
        for mask, score in zip(masks, scores):
            ys, xs = np.where(mask)
            if len(ys) == 0:
                bbox = [0, 0, 0, 0]
            else:
                bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            result_masks.append(SegmentationMask(
                mask=mask,
                score=float(score),
                area=int(mask.sum()),
                bbox=bbox,
            ))
        h, w = masks.shape[1:]
        return SegmentationResult(masks=result_masks, image_size=(h, w))
