"""Rule definitions for visual reasoning (Prolog-style)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurovision.symbolic.reasoner import Fact, SymbolicReasoner


@dataclass
class RuleTemplate:
    """A parameterized rule template."""

    name: str
    description: str
    pattern: str  # Human-readable pattern
    conditions: list[tuple[str, ...]]
    conclusion: tuple[str, ...]
    priority: int = 0


class RuleEngine:
    """Rule engine with predefined visual reasoning rules.

    Provides a library of common visual reasoning rules and
    domain-specific rule templates.
    """

    def __init__(self):
        self.reasoner = SymbolicReasoner()
        self.templates: dict[str, RuleTemplate] = {}
        self._custom_rules: list[Callable] = []

    def register_template(self, template: RuleTemplate) -> None:
        """Register a rule template."""
        self.templates[template.name] = template
        self.reasoner.add_rule(
            template.name,
            template.conditions,
            template.conclusion,
            confidence=1.0,
        )

    def load_spatial_rules(self) -> None:
        """Load common spatial reasoning rules."""
        rules = [
            RuleTemplate(
                name="above_inverse",
                description="If A is above B, then B is below A",
                pattern="above(?x, ?y) → below(?y, ?x)",
                conditions=[("above", "?x", "?y")],
                conclusion=("below", "?y", "?x"),
            ),
            RuleTemplate(
                name="left_inverse",
                description="If A is left of B, then B is right of A",
                pattern="left_of(?x, ?y) → right_of(?y, ?x)",
                conditions=[("left_of", "?x", "?y")],
                conclusion=("right_of", "?y", "?x"),
            ),
            RuleTemplate(
                name="inside_implies_near",
                description="If A is inside B, then A is near B",
                pattern="inside(?x, ?y) → near(?x, ?y)",
                conditions=[("inside", "?x", "?y")],
                conclusion=("near", "?x", "?y"),
            ),
            RuleTemplate(
                name="on_top_implies_above",
                description="If A is on top of B, then A is above B",
                pattern="on_top_of(?x, ?y) → above(?x, ?y)",
                conditions=[("on_top_of", "?x", "?y")],
                conclusion=("above", "?x", "?y"),
            ),
            RuleTemplate(
                name="transitivity_above",
                description="If A is above B and B is above C, then A is above C",
                pattern="above(?x, ?y) ∧ above(?y, ?z) → above(?x, ?z)",
                conditions=[("above", "?x", "?y"), ("above", "?y", "?z")],
                conclusion=("above", "?x", "?z"),
                priority=1,
            ),
        ]
        for rule in rules:
            self.register_template(rule)

    def load_scene_rules(self) -> None:
        """Load scene understanding rules."""
        rules = [
            RuleTemplate(
                name="person_sitting",
                description="Person on furniture implies sitting",
                pattern="on_top_of(?p, ?f) ∧ is_a(?p, person) ∧ is_a(?f, furniture) → sitting(?p, ?f)",
                conditions=[
                    ("on_top_of", "?p", "?f"),
                    ("is_a", "?p", "person"),
                    ("is_a", "?f", "furniture"),
                ],
                conclusion=("sitting", "?p", "?f"),
            ),
            RuleTemplate(
                name="person_holding",
                description="Person near small object implies potential holding",
                pattern="near(?p, ?o) ∧ is_a(?p, person) ∧ small(?o) → possibly_holding(?p, ?o)",
                conditions=[
                    ("near", "?p", "?o"),
                    ("is_a", "?p", "person"),
                    ("small", "?o"),
                ],
                conclusion=("possibly_holding", "?p", "?o"),
            ),
            RuleTemplate(
                name="vehicle_on_road",
                description="Vehicle near road implies on_road",
                pattern="near(?v, ?r) ∧ is_a(?v, vehicle) ∧ is_a(?r, road) → on_road(?v)",
                conditions=[
                    ("near", "?v", "?r"),
                    ("is_a", "?v", "vehicle"),
                    ("is_a", "?r", "road"),
                ],
                conclusion=("on_road", "?v"),
            ),
        ]
        for rule in rules:
            self.register_template(rule)

    def load_solar_inspection_rules(self) -> None:
        """Load rules for solar panel defect reasoning."""
        rules = [
            RuleTemplate(
                name="crack_severity",
                description="Large crack implies high severity",
                pattern="has_defect(?p, crack) ∧ large(?p) → high_severity(?p)",
                conditions=[
                    ("has_defect", "?p", "crack"),
                    ("large_defect", "?p"),
                ],
                conclusion=("high_severity", "?p"),
            ),
            RuleTemplate(
                name="hotspot_adjacent",
                description="Hotspot near crack implies structural risk",
                pattern="has_defect(?p, hotspot) ∧ has_defect(?p, crack) → structural_risk(?p)",
                conditions=[
                    ("has_defect", "?p", "hotspot"),
                    ("has_defect", "?p", "crack"),
                ],
                conclusion=("structural_risk", "?p"),
            ),
            RuleTemplate(
                name="multiple_defects",
                description="Panel with multiple defects needs priority inspection",
                pattern="defect_count(?p, high) → priority_inspection(?p)",
                conditions=[("defect_count_high", "?p")],
                conclusion=("priority_inspection", "?p"),
            ),
            RuleTemplate(
                name="soiling_pattern",
                description="Soiling across multiple panels suggests environmental issue",
                pattern="has_defect(?p1, soiling) ∧ has_defect(?p2, soiling) ∧ adjacent(?p1, ?p2) → environmental_soiling(?p1, ?p2)",
                conditions=[
                    ("has_defect", "?p1", "soiling"),
                    ("has_defect", "?p2", "soiling"),
                    ("adjacent", "?p1", "?p2"),
                ],
                conclusion=("environmental_soiling", "?p1", "?p2"),
            ),
        ]
        for rule in rules:
            self.register_template(rule)

    def add_facts_from_detections(
        self,
        detections: list[dict[str, Any]],
    ) -> None:
        """Convert detection results to logical facts.

        Args:
            detections: List of dicts with 'label', 'bbox', 'confidence' keys.
        """
        for i, det in enumerate(detections):
            obj_id = f"obj_{i}"
            self.reasoner.add_fact("is_a", obj_id, det["label"], confidence=det.get("confidence", 1.0))

            if "attributes" in det:
                for attr, val in det["attributes"].items():
                    self.reasoner.add_fact(attr, obj_id, str(val))

    def infer_all(self) -> list[Fact]:
        """Run forward chaining on all loaded rules."""
        return self.reasoner.forward_chain()

    def prove(self, predicate: str, *args: str) -> bool:
        """Try to prove a goal via backward chaining."""
        result = self.reasoner.backward_chain(predicate, *args)
        return result.satisfied
