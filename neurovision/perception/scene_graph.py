"""Scene graph generation from images."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class SceneObject:
    """An object node in the scene graph."""

    id: int
    label: str
    bbox: list[float]
    confidence: float
    attributes: dict = field(default_factory=dict)
    features: Optional[torch.Tensor] = None


@dataclass
class SceneRelation:
    """A relation edge in the scene graph."""

    subject_id: int
    object_id: int
    predicate: str
    confidence: float


@dataclass
class SceneGraph:
    """A scene graph representing objects and their relations."""

    objects: list[SceneObject]
    relations: list[SceneRelation]
    image_size: tuple[int, int] = (0, 0)

    @property
    def num_objects(self) -> int:
        return len(self.objects)

    @property
    def num_relations(self) -> int:
        return len(self.relations)

    def get_object(self, obj_id: int) -> Optional[SceneObject]:
        for obj in self.objects:
            if obj.id == obj_id:
                return obj
        return None

    def get_relations_for(self, obj_id: int) -> list[SceneRelation]:
        return [r for r in self.relations if r.subject_id == obj_id or r.object_id == obj_id]

    def to_triples(self) -> list[tuple[str, str, str]]:
        """Convert to list of (subject, predicate, object) triples."""
        triples = []
        for rel in self.relations:
            subj = self.get_object(rel.subject_id)
            obj = self.get_object(rel.object_id)
            if subj and obj:
                triples.append((subj.label, rel.predicate, obj.label))
        return triples

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "objects": [
                {
                    "id": o.id,
                    "label": o.label,
                    "bbox": o.bbox,
                    "confidence": o.confidence,
                    "attributes": o.attributes,
                }
                for o in self.objects
            ],
            "relations": [
                {
                    "subject_id": r.subject_id,
                    "object_id": r.object_id,
                    "predicate": r.predicate,
                    "confidence": r.confidence,
                }
                for r in self.relations
            ],
        }


SPATIAL_RELATIONS = [
    "above", "below", "left_of", "right_of",
    "in_front_of", "behind", "inside", "on_top_of", "near",
]


class RelationClassifier(nn.Module):
    """Classifies spatial and semantic relations between object pairs."""

    def __init__(self, feature_dim: int = 768, num_relations: int = 20):
        super().__init__()
        # Takes concatenated features of two objects + spatial features
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim * 2 + 8, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_relations),
        )

    def forward(self, subject_feat: torch.Tensor, object_feat: torch.Tensor,
                spatial_feat: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([subject_feat, object_feat, spatial_feat], dim=-1)
        return self.mlp(combined)


class SceneGraphGenerator:
    """Generate scene graphs from images.

    Combines object detection with relation classification to produce
    structured scene graphs.
    """

    def __init__(
        self,
        detector_model: str = "yolov8m",
        enable_clip: bool = True,
        relation_threshold: float = 0.3,
        max_objects: int = 30,
        device: Optional[str] = None,
    ):
        self.relation_threshold = relation_threshold
        self.max_objects = max_objects
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._detector = None
        self._detector_model = detector_model
        self._enable_clip = enable_clip
        self._relation_classifier = None

    def _get_detector(self):
        if self._detector is None:
            from neurovision.perception.detector import ObjectDetector

            self._detector = ObjectDetector(
                yolo_model=self._detector_model,
                enable_clip=self._enable_clip,
                device=self.device,
            )
        return self._detector

    def _compute_spatial_features(
        self, box1: list[float], box2: list[float], image_size: tuple[int, int]
    ) -> np.ndarray:
        """Compute spatial relation features between two bounding boxes."""
        w, h = image_size
        x1_1, y1_1, x2_1, y2_1 = [c / max(w, 1) for c in box1]
        x1_2, y1_2, x2_2, y2_2 = [c / max(h, 1) for c in box2]
        cx1, cy1 = (x1_1 + x2_1) / 2, (y1_1 + y2_1) / 2
        cx2, cy2 = (x1_2 + x2_2) / 2, (y1_2 + y2_2) / 2
        return np.array([
            cx1 - cx2,  # relative x
            cy1 - cy2,  # relative y
            (x2_1 - x1_1) / max(x2_2 - x1_2, 1e-6),  # width ratio
            (y2_1 - y1_1) / max(y2_2 - y1_2, 1e-6),  # height ratio
            cx1, cy1,  # subject center
            cx2, cy2,  # object center
        ], dtype=np.float32)

    def _classify_spatial_relation(
        self, box1: list[float], box2: list[float], image_size: tuple[int, int]
    ) -> list[tuple[str, float]]:
        """Classify spatial relations using heuristics."""
        w, h = image_size
        cx1 = (box1[0] + box1[2]) / 2
        cy1 = (box1[1] + box1[3]) / 2
        cx2 = (box2[0] + box2[2]) / 2
        cy2 = (box2[1] + box2[3]) / 2
        dx = (cx1 - cx2) / max(w, 1)
        dy = (cy1 - cy2) / max(h, 1)
        dist = np.sqrt(dx ** 2 + dy ** 2)

        relations = []
        if dy < -0.05:
            relations.append(("above", min(1.0, abs(dy) * 5)))
        if dy > 0.05:
            relations.append(("below", min(1.0, abs(dy) * 5)))
        if dx < -0.05:
            relations.append(("left_of", min(1.0, abs(dx) * 5)))
        if dx > 0.05:
            relations.append(("right_of", min(1.0, abs(dx) * 5)))
        if dist < 0.15:
            relations.append(("near", 1.0 - dist / 0.15))

        # Check containment
        if (box1[0] >= box2[0] and box1[1] >= box2[1] and
                box1[2] <= box2[2] and box1[3] <= box2[3]):
            relations.append(("inside", 0.9))
        if abs(dy) < 0.05 and cy1 < cy2:
            relations.append(("on_top_of", 0.7))

        return [(r, c) for r, c in relations if c >= self.relation_threshold]

    def generate(
        self,
        image: Image.Image,
        confidence_threshold: float = 0.5,
    ) -> SceneGraph:
        """Generate a scene graph from an image.

        Args:
            image: PIL input image.
            confidence_threshold: Minimum detection confidence.

        Returns:
            SceneGraph with objects and relations.
        """
        detector = self._get_detector()
        result = detector.detect(image, confidence_threshold)

        detections = result.detections[:self.max_objects]
        objects = []
        for i, det in enumerate(detections):
            objects.append(SceneObject(
                id=i,
                label=det.class_name,
                bbox=det.bbox,
                confidence=det.confidence,
            ))

        relations = []
        for i, obj_i in enumerate(objects):
            for j, obj_j in enumerate(objects):
                if i == j:
                    continue
                spatial_rels = self._classify_spatial_relation(
                    obj_i.bbox, obj_j.bbox, result.image_size
                )
                for predicate, conf in spatial_rels:
                    relations.append(SceneRelation(
                        subject_id=obj_i.id,
                        object_id=obj_j.id,
                        predicate=predicate,
                        confidence=conf,
                    ))

        return SceneGraph(
            objects=objects,
            relations=relations,
            image_size=result.image_size,
        )
