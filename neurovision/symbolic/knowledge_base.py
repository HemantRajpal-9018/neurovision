"""Domain knowledge representation for visual reasoning."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from neurovision.symbolic.reasoner import Fact, Rule, SymbolicReasoner


@dataclass
class Concept:
    """A concept in the knowledge base."""

    name: str
    category: str
    attributes: dict[str, Any] = field(default_factory=dict)
    parent: Optional[str] = None
    children: list[str] = field(default_factory=list)


@dataclass
class Relation:
    """A relation type between concepts."""

    name: str
    domain: str  # subject type
    range: str  # object type
    symmetric: bool = False
    transitive: bool = False
    inverse: Optional[str] = None


class KnowledgeBase:
    """Structured domain knowledge for visual reasoning.

    Manages a hierarchy of concepts, relations, and domain-specific
    rules that constrain and guide visual interpretation.
    """

    def __init__(self):
        self.concepts: dict[str, Concept] = {}
        self.relations: dict[str, Relation] = {}
        self.reasoner = SymbolicReasoner()
        self._taxonomy: dict[str, list[str]] = {}

    def add_concept(
        self,
        name: str,
        category: str,
        parent: Optional[str] = None,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Concept:
        """Add a concept to the knowledge base.

        Args:
            name: Concept name (e.g., "dog", "car").
            category: Category (e.g., "animal", "vehicle").
            parent: Parent concept for taxonomy.
            attributes: Concept attributes.

        Returns:
            The created Concept.
        """
        concept = Concept(
            name=name,
            category=category,
            parent=parent,
            attributes=attributes or {},
        )
        self.concepts[name] = concept

        if parent and parent in self.concepts:
            self.concepts[parent].children.append(name)

        self._taxonomy.setdefault(category, []).append(name)
        self.reasoner.add_fact("is_a", name, category)
        if parent:
            self.reasoner.add_fact("subclass_of", name, parent)

        return concept

    def add_relation(
        self,
        name: str,
        domain: str,
        range_type: str,
        symmetric: bool = False,
        transitive: bool = False,
        inverse: Optional[str] = None,
    ) -> Relation:
        """Define a relation type.

        Args:
            name: Relation name.
            domain: Subject type.
            range_type: Object type.
            symmetric: Whether R(a,b) implies R(b,a).
            transitive: Whether R(a,b) and R(b,c) implies R(a,c).
            inverse: Name of the inverse relation.

        Returns:
            The created Relation.
        """
        relation = Relation(
            name=name,
            domain=domain,
            range=range_type,
            symmetric=symmetric,
            transitive=transitive,
            inverse=inverse,
        )
        self.relations[name] = relation

        if symmetric:
            self.reasoner.add_rule(
                f"{name}_symmetric",
                [(name, "?x", "?y")],
                (name, "?y", "?x"),
            )
        if transitive:
            self.reasoner.add_rule(
                f"{name}_transitive",
                [(name, "?x", "?y"), (name, "?y", "?z")],
                (name, "?x", "?z"),
            )
        return relation

    def assert_fact(self, predicate: str, *args: str, confidence: float = 1.0) -> None:
        """Assert a fact in the knowledge base."""
        self.reasoner.add_fact(predicate, *args, confidence=confidence)

    def query(self, predicate: str, *args: str) -> list[Fact]:
        """Query the knowledge base."""
        return self.reasoner.query(predicate, *args)

    def infer(self) -> list[Fact]:
        """Run forward inference to derive new facts."""
        return self.reasoner.forward_chain()

    def is_a(self, concept: str, category: str) -> bool:
        """Check if a concept belongs to a category (with inheritance)."""
        if concept == category:
            return True
        c = self.concepts.get(concept)
        while c is not None:
            if c.category == category or c.name == category:
                return True
            c = self.concepts.get(c.parent) if c.parent else None
        return False

    def get_concepts_by_category(self, category: str) -> list[str]:
        """Get all concepts in a category."""
        return self._taxonomy.get(category, [])

    def get_attributes(self, concept_name: str) -> dict[str, Any]:
        """Get attributes for a concept, inheriting from parents."""
        attrs = {}
        c = self.concepts.get(concept_name)
        chain = []
        while c is not None:
            chain.append(c)
            c = self.concepts.get(c.parent) if c.parent else None
        for c in reversed(chain):
            attrs.update(c.attributes)
        return attrs

    def save(self, path: str | Path) -> None:
        """Save the knowledge base to JSON."""
        data = {
            "concepts": {
                name: {
                    "category": c.category,
                    "parent": c.parent,
                    "attributes": c.attributes,
                    "children": c.children,
                }
                for name, c in self.concepts.items()
            },
            "relations": {
                name: {
                    "domain": r.domain,
                    "range": r.range,
                    "symmetric": r.symmetric,
                    "transitive": r.transitive,
                    "inverse": r.inverse,
                }
                for name, r in self.relations.items()
            },
            "facts": [
                {"predicate": f.predicate, "args": list(f.args), "confidence": f.confidence}
                for f in self.reasoner.facts
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2))

    def load(self, path: str | Path) -> None:
        """Load the knowledge base from JSON."""
        data = json.loads(Path(path).read_text())
        for name, cdata in data.get("concepts", {}).items():
            self.add_concept(name, cdata["category"], cdata.get("parent"), cdata.get("attributes"))
        for name, rdata in data.get("relations", {}).items():
            self.add_relation(
                name, rdata["domain"], rdata["range"],
                rdata.get("symmetric", False), rdata.get("transitive", False),
                rdata.get("inverse"),
            )
        for fdata in data.get("facts", []):
            self.reasoner.add_fact(fdata["predicate"], *fdata["args"], confidence=fdata.get("confidence", 1.0))

    def build_visual_domain(self) -> None:
        """Pre-populate with common visual reasoning concepts."""
        # Object categories
        for cat in ["person", "animal", "vehicle", "furniture", "food", "electronic"]:
            self.add_concept(cat, "object_category")

        # Spatial relations
        for rel in ["above", "below", "left_of", "right_of", "near", "inside", "on_top_of"]:
            is_sym = rel == "near"
            self.add_relation(rel, "object", "object", symmetric=is_sym)

        # Transitive relations
        self.add_relation("part_of", "object", "object", transitive=True)
        self.add_relation("contains", "object", "object", transitive=True, inverse="part_of")

        # Inference rules
        self.reasoner.add_rule(
            "above_implies_not_below",
            [("above", "?x", "?y")],
            ("not_below", "?x", "?y"),
        )
        self.reasoner.add_rule(
            "person_riding_animal",
            [("on_top_of", "?person", "?animal"), ("is_a", "?person", "person"), ("is_a", "?animal", "animal")],
            ("riding", "?person", "?animal"),
        )
