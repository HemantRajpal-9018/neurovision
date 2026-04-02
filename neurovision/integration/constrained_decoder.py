"""Logically constrained LLM decoding for vision-language tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class Constraint:
    """A decoding constraint."""

    name: str
    type: str  # "must_include", "must_not_include", "format", "logical"
    value: Any
    weight: float = 1.0


@dataclass
class DecodingResult:
    """Result of constrained decoding."""

    text: str
    score: float
    constraints_satisfied: list[str]
    constraints_violated: list[str]
    all_satisfied: bool


class ConstrainedDecoder:
    """Logically constrained decoding for language model outputs.

    Applies hard and soft constraints during text generation to ensure
    outputs are consistent with visual observations and logical rules.

    Constraint types:
    - must_include: Required tokens/phrases in output
    - must_not_include: Forbidden tokens/phrases
    - format: Output format requirements
    - logical: Logical consistency constraints from symbolic reasoning
    """

    def __init__(self, temperature: float = 1.0, max_retries: int = 3):
        self.temperature = temperature
        self.max_retries = max_retries
        self.constraints: list[Constraint] = []

    def add_constraint(
        self,
        name: str,
        constraint_type: str,
        value: Any,
        weight: float = 1.0,
    ) -> None:
        """Add a decoding constraint.

        Args:
            name: Constraint identifier.
            constraint_type: Type of constraint.
            value: Constraint specification.
            weight: Soft constraint weight.
        """
        self.constraints.append(Constraint(
            name=name,
            type=constraint_type,
            value=value,
            weight=weight,
        ))

    def add_visual_constraints(
        self,
        detected_objects: list[str],
        scene_relations: list[tuple[str, str, str]],
    ) -> None:
        """Add constraints from visual perception.

        Args:
            detected_objects: List of detected object labels.
            scene_relations: List of (subject, predicate, object) triples.
        """
        for obj in detected_objects:
            self.add_constraint(
                f"object_{obj}",
                "logical",
                {"predicate": "exists", "object": obj},
                weight=0.5,
            )
        for subj, pred, obj in scene_relations:
            self.add_constraint(
                f"relation_{subj}_{pred}_{obj}",
                "logical",
                {"subject": subj, "predicate": pred, "object": obj},
                weight=0.3,
            )

    def validate_output(self, text: str) -> DecodingResult:
        """Validate text against all constraints.

        Args:
            text: Generated text to validate.

        Returns:
            DecodingResult with satisfaction status.
        """
        satisfied = []
        violated = []
        text_lower = text.lower()

        for c in self.constraints:
            if c.type == "must_include":
                if isinstance(c.value, str) and c.value.lower() in text_lower:
                    satisfied.append(c.name)
                elif isinstance(c.value, list) and any(v.lower() in text_lower for v in c.value):
                    satisfied.append(c.name)
                else:
                    violated.append(c.name)

            elif c.type == "must_not_include":
                if isinstance(c.value, str) and c.value.lower() not in text_lower:
                    satisfied.append(c.name)
                elif isinstance(c.value, list) and all(v.lower() not in text_lower for v in c.value):
                    satisfied.append(c.name)
                else:
                    violated.append(c.name)

            elif c.type == "format":
                validator = c.value
                if callable(validator) and validator(text):
                    satisfied.append(c.name)
                else:
                    violated.append(c.name)

            elif c.type == "logical":
                if self._check_logical_constraint(text, c.value):
                    satisfied.append(c.name)
                else:
                    violated.append(c.name)

        total_weight = sum(c.weight for c in self.constraints) or 1.0
        sat_weight = sum(c.weight for c in self.constraints if c.name in satisfied)
        score = sat_weight / total_weight

        return DecodingResult(
            text=text,
            score=score,
            constraints_satisfied=satisfied,
            constraints_violated=violated,
            all_satisfied=len(violated) == 0,
        )

    def constrained_rerank(
        self,
        candidates: list[str],
        scores: Optional[list[float]] = None,
        constraint_weight: float = 0.5,
    ) -> list[DecodingResult]:
        """Re-rank candidate texts by constraint satisfaction.

        Args:
            candidates: List of candidate texts.
            scores: Optional generation scores.
            constraint_weight: Weight for constraint score vs generation score.

        Returns:
            Sorted list of DecodingResult (best first).
        """
        if scores is None:
            scores = [1.0] * len(candidates)

        results = []
        for text, gen_score in zip(candidates, scores):
            result = self.validate_output(text)
            combined_score = (
                (1 - constraint_weight) * gen_score
                + constraint_weight * result.score
            )
            result.score = combined_score
            results.append(result)

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def _check_logical_constraint(self, text: str, constraint_spec: dict) -> bool:
        """Check a logical constraint against generated text."""
        text_lower = text.lower()
        pred = constraint_spec.get("predicate", "")
        obj = constraint_spec.get("object", "")
        subj = constraint_spec.get("subject", "")

        if pred == "exists":
            return obj.lower() in text_lower

        if subj and pred and obj:
            return (subj.lower() in text_lower and obj.lower() in text_lower)

        return True

    def clear_constraints(self) -> None:
        """Remove all constraints."""
        self.constraints.clear()
