"""Concept Bottleneck Model for interpretable vision.

Based on: Koh et al., "Concept Bottleneck Models" (ICML 2020).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CBMOutput:
    """Output from the Concept Bottleneck Model."""

    predictions: torch.Tensor  # (N, num_classes) class logits
    concept_activations: torch.Tensor  # (N, num_concepts) concept probabilities
    concept_contributions: Optional[torch.Tensor] = None  # (N, num_concepts, num_classes)

    @property
    def predicted_classes(self) -> torch.Tensor:
        return self.predictions.argmax(dim=-1)

    @property
    def concept_probs(self) -> torch.Tensor:
        return self.concept_activations.sigmoid()


class ConceptPredictor(nn.Module):
    """Predicts concept activations from visual features."""

    def __init__(self, feature_dim: int, num_concepts: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_concepts),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ConceptToClass(nn.Module):
    """Predicts final classes from concept activations (interpretable layer)."""

    def __init__(self, num_concepts: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(num_concepts, num_classes)

    def forward(self, concept_probs: torch.Tensor) -> torch.Tensor:
        return self.linear(concept_probs)

    @property
    def concept_weights(self) -> torch.Tensor:
        """Return the weight matrix showing concept→class contributions."""
        return self.linear.weight.data


class ConceptBottleneckModel(nn.Module):
    """Concept Bottleneck Model: image → concepts → classes.

    Provides interpretability by forcing predictions to go through
    an intermediate concept layer. Each concept is human-understandable
    (e.g., "has_wings", "is_red") and its activation can be inspected.

    Supports:
    - Independent training (concepts & classes trained separately)
    - Joint training (end-to-end)
    - Concept intervention (manually set concept values at test time)
    """

    def __init__(
        self,
        feature_dim: int = 768,
        num_concepts: int = 112,
        num_classes: int = 200,
        concept_names: Optional[list[str]] = None,
        class_names: Optional[list[str]] = None,
        hidden_dim: int = 256,
        use_sigmoid: bool = True,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.concept_names = concept_names or [f"concept_{i}" for i in range(num_concepts)]
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.use_sigmoid = use_sigmoid

        self.concept_predictor = ConceptPredictor(feature_dim, num_concepts, hidden_dim)
        self.class_predictor = ConceptToClass(num_concepts, num_classes)

    def forward(
        self,
        features: torch.Tensor,
        concept_overrides: Optional[torch.Tensor] = None,
    ) -> CBMOutput:
        """Forward pass through concept bottleneck.

        Args:
            features: Visual features (N, feature_dim).
            concept_overrides: Optional (N, num_concepts) to manually set concepts.

        Returns:
            CBMOutput with predictions and concept activations.
        """
        concept_logits = self.concept_predictor(features)

        if concept_overrides is not None:
            concept_probs = concept_overrides
        elif self.use_sigmoid:
            concept_probs = concept_logits.sigmoid()
        else:
            concept_probs = concept_logits

        class_logits = self.class_predictor(concept_probs)

        # Compute concept contributions: how much each concept pushes toward each class
        weights = self.class_predictor.concept_weights  # (num_classes, num_concepts)
        contributions = concept_probs.unsqueeze(-1) * weights.T.unsqueeze(0)

        return CBMOutput(
            predictions=class_logits,
            concept_activations=concept_logits,
            concept_contributions=contributions,
        )

    def explain_prediction(
        self,
        features: torch.Tensor,
        top_k: int = 5,
    ) -> list[dict]:
        """Get human-readable explanation for predictions.

        Args:
            features: Visual features (N, feature_dim).
            top_k: Number of top concepts to show.

        Returns:
            List of dicts with class prediction and contributing concepts.
        """
        output = self.forward(features)
        explanations = []

        for i in range(features.shape[0]):
            class_idx = output.predicted_classes[i].item()
            class_name = self.class_names[class_idx]
            probs = output.concept_probs[i]
            contributions = output.concept_contributions[i, :, class_idx]

            top_indices = contributions.abs().topk(top_k).indices.tolist()
            top_concepts = [
                {
                    "concept": self.concept_names[idx],
                    "activation": float(probs[idx]),
                    "contribution": float(contributions[idx]),
                }
                for idx in top_indices
            ]

            explanations.append({
                "predicted_class": class_name,
                "confidence": float(output.predictions[i].softmax(dim=-1)[class_idx]),
                "top_concepts": top_concepts,
            })

        return explanations

    def intervene(
        self,
        features: torch.Tensor,
        concept_index: int,
        value: float,
    ) -> CBMOutput:
        """Test-time concept intervention.

        Manually set a concept's value and observe the effect on the prediction.

        Args:
            features: Visual features (N, feature_dim).
            concept_index: Index of concept to override.
            value: New concept value (0-1).

        Returns:
            CBMOutput with the intervention applied.
        """
        concept_logits = self.concept_predictor(features)
        concept_probs = concept_logits.sigmoid() if self.use_sigmoid else concept_logits
        concept_probs = concept_probs.clone()
        concept_probs[:, concept_index] = value
        return self.forward(features, concept_overrides=concept_probs)

    def compute_loss(
        self,
        features: torch.Tensor,
        concept_labels: torch.Tensor,
        class_labels: torch.Tensor,
        concept_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute joint concept + classification loss.

        Args:
            features: Visual features (N, feature_dim).
            concept_labels: Ground-truth concepts (N, num_concepts).
            class_labels: Ground-truth classes (N,).
            concept_weight: Weight for concept loss.

        Returns:
            Dict with 'total', 'concept', and 'class' losses.
        """
        output = self.forward(features)
        concept_loss = F.binary_cross_entropy_with_logits(
            output.concept_activations, concept_labels.float()
        )
        class_loss = F.cross_entropy(output.predictions, class_labels)
        total = class_loss + concept_weight * concept_loss
        return {"total": total, "concept": concept_loss, "class": class_loss}
