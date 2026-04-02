"""Zero-shot visual grounding with LLM assistance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image


@dataclass
class GroundingResult:
    """Result of visual grounding: linking text to image regions."""

    query: str
    bbox: Optional[list[float]]  # [x1, y1, x2, y2]
    confidence: float
    matched_object: Optional[str] = None
    region_features: Optional[torch.Tensor] = None


class VisualGrounder:
    """Zero-shot visual grounding: find image regions matching text descriptions.

    Uses CLIP similarity between text queries and detected object crops
    to ground language in visual space. Optionally uses an LLM to
    decompose complex referring expressions.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        use_llm_decomposition: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_llm_decomposition = use_llm_decomposition
        self._clip = None
        self._detector = None

    def _get_clip(self):
        if self._clip is None:
            from neurovision.models.clip_wrapper import CLIPWrapper

            self._clip = CLIPWrapper(device=self.device)
        return self._clip

    def _get_detector(self):
        if self._detector is None:
            from neurovision.perception.detector import ObjectDetector

            self._detector = ObjectDetector(device=self.device)
        return self._detector

    def ground(
        self,
        image: Image.Image,
        query: str,
        confidence_threshold: float = 0.2,
    ) -> GroundingResult:
        """Ground a text query in an image.

        Args:
            image: Input PIL image.
            query: Text description to locate (e.g., "the red car on the left").
            confidence_threshold: Minimum detection confidence.

        Returns:
            GroundingResult with the best matching region.
        """
        detector = self._get_detector()
        clip = self._get_clip()

        # Detect candidate regions
        result = detector.detect(image, confidence_threshold)
        if not result.detections:
            return GroundingResult(query=query, bbox=None, confidence=0.0)

        # Extract crops and compute CLIP similarity
        crops = []
        boxes = []
        labels = []
        for det in result.detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            crop = image.crop((max(0, x1), max(0, y1), x2, y2))
            if crop.size[0] > 0 and crop.size[1] > 0:
                crops.append(crop)
                boxes.append(det.bbox)
                labels.append(det.class_name)

        if not crops:
            return GroundingResult(query=query, bbox=None, confidence=0.0)

        # Compute similarity between query and each crop
        output = clip.compute_similarity(crops, [query])
        similarities = output.logits_per_image.squeeze(-1)
        best_idx = similarities.argmax().item()
        best_score = float(similarities[best_idx])

        # Normalize score to [0, 1]
        confidence = float(torch.sigmoid(torch.tensor(best_score / 100.0)))

        return GroundingResult(
            query=query,
            bbox=boxes[best_idx],
            confidence=confidence,
            matched_object=labels[best_idx],
        )

    def ground_multiple(
        self,
        image: Image.Image,
        queries: list[str],
        confidence_threshold: float = 0.2,
    ) -> list[GroundingResult]:
        """Ground multiple queries in the same image.

        Args:
            image: Input PIL image.
            queries: List of text descriptions.
            confidence_threshold: Minimum detection confidence.

        Returns:
            List of GroundingResult for each query.
        """
        detector = self._get_detector()
        clip = self._get_clip()

        result = detector.detect(image, confidence_threshold)
        if not result.detections:
            return [GroundingResult(query=q, bbox=None, confidence=0.0) for q in queries]

        crops = []
        boxes = []
        labels = []
        for det in result.detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]
            crop = image.crop((max(0, x1), max(0, y1), x2, y2))
            if crop.size[0] > 0 and crop.size[1] > 0:
                crops.append(crop)
                boxes.append(det.bbox)
                labels.append(det.class_name)

        if not crops:
            return [GroundingResult(query=q, bbox=None, confidence=0.0) for q in queries]

        output = clip.compute_similarity(crops, queries)
        results = []
        for i, query in enumerate(queries):
            sims = output.logits_per_text[i] if output.logits_per_text is not None else output.logits_per_image[:, i]
            best_idx = sims.argmax().item()
            confidence = float(torch.sigmoid(torch.tensor(float(sims[best_idx]) / 100.0)))
            results.append(GroundingResult(
                query=query,
                bbox=boxes[best_idx],
                confidence=confidence,
                matched_object=labels[best_idx],
            ))
        return results

    def decompose_expression(self, expression: str) -> list[str]:
        """Decompose a complex referring expression into simpler components.

        For example: "the large dog next to the red car" →
        ["large dog", "red car", "next to"]

        Args:
            expression: Complex referring expression.

        Returns:
            List of simpler sub-expressions.
        """
        # Simple rule-based decomposition
        spatial_preps = ["next to", "near", "on top of", "in front of", "behind",
                         "left of", "right of", "above", "below", "inside"]

        for prep in spatial_preps:
            if prep in expression.lower():
                parts = expression.lower().split(prep)
                return [p.strip() for p in parts if p.strip()] + [prep]

        return [expression]
