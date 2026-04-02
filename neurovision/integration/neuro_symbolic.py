"""Unified neuro-symbolic pipeline: perception → symbolic → integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from PIL import Image

from neurovision.perception.scene_graph import SceneGraph, SceneGraphGenerator
from neurovision.symbolic.knowledge_base import KnowledgeBase
from neurovision.symbolic.reasoner import Fact, SymbolicReasoner
from neurovision.symbolic.rules import RuleEngine


@dataclass
class NeuroSymbolicOutput:
    """Output from the neuro-symbolic pipeline."""

    scene_graph: SceneGraph
    inferred_facts: list[Fact]
    reasoning_log: list[str] = field(default_factory=list)
    raw_features: Optional[torch.Tensor] = None

    @property
    def objects(self) -> list[dict]:
        return [
            {"id": o.id, "label": o.label, "bbox": o.bbox, "confidence": o.confidence}
            for o in self.scene_graph.objects
        ]

    @property
    def relations(self) -> list[tuple[str, str, str]]:
        return self.scene_graph.to_triples()

    @property
    def facts(self) -> list[str]:
        return [str(f) for f in self.inferred_facts]


class NeuroSymbolicPipeline:
    """End-to-end neurosymbolic vision pipeline.

    Combines:
    1. Perception: detect objects, generate scene graph
    2. Symbol grounding: map detections to logical facts
    3. Symbolic reasoning: apply rules and infer new facts
    4. Integration: combine neural and symbolic outputs

    This pipeline bridges the gap between sub-symbolic (neural) and
    symbolic (logical) representations for richer visual understanding.
    """

    def __init__(
        self,
        detector_model: str = "yolov8m",
        enable_clip: bool = True,
        knowledge_base: Optional[KnowledgeBase] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.scene_graph_gen = SceneGraphGenerator(
            detector_model=detector_model,
            enable_clip=enable_clip,
            device=self.device,
        )
        self.kb = knowledge_base or KnowledgeBase()
        self.rule_engine = RuleEngine()
        self.rule_engine.load_spatial_rules()
        self.rule_engine.load_scene_rules()
        self._initialized = False

    def _init_knowledge(self) -> None:
        """Initialize default knowledge base if not already done."""
        if self._initialized:
            return
        self.kb.build_visual_domain()
        self._initialized = True

    def process(
        self,
        image: Image.Image,
        additional_facts: Optional[list[tuple[str, ...]]] = None,
        confidence_threshold: float = 0.5,
    ) -> NeuroSymbolicOutput:
        """Process an image through the full neuro-symbolic pipeline.

        Args:
            image: Input PIL image.
            additional_facts: Extra facts to assert before reasoning.
            confidence_threshold: Minimum detection confidence.

        Returns:
            NeuroSymbolicOutput with scene understanding.
        """
        self._init_knowledge()
        log: list[str] = []

        # Step 1: Generate scene graph (perception)
        scene_graph = self.scene_graph_gen.generate(image, confidence_threshold)
        log.append(f"Detected {scene_graph.num_objects} objects, {scene_graph.num_relations} relations")

        # Step 2: Ground detections as logical facts
        reasoner = SymbolicReasoner()

        for obj in scene_graph.objects:
            reasoner.add_fact("is_a", f"obj_{obj.id}", obj.label, confidence=obj.confidence)
            reasoner.add_fact("detected", f"obj_{obj.id}", confidence=obj.confidence)

        for rel in scene_graph.relations:
            reasoner.add_fact(
                rel.predicate,
                f"obj_{rel.subject_id}",
                f"obj_{rel.object_id}",
                confidence=rel.confidence,
            )

        # Add rules from rule engine
        for rule in self.rule_engine.reasoner.rules:
            reasoner.rules.append(rule)

        # Add any additional facts
        if additional_facts:
            for fact_tuple in additional_facts:
                reasoner.add_fact(fact_tuple[0], *fact_tuple[1:])

        # Step 3: Forward chain reasoning
        new_facts = reasoner.forward_chain()
        log.append(f"Inferred {len(new_facts)} new facts")

        return NeuroSymbolicOutput(
            scene_graph=scene_graph,
            inferred_facts=new_facts,
            reasoning_log=log,
        )

    def query(
        self,
        image: Image.Image,
        predicate: str,
        *args: str,
    ) -> list[Fact]:
        """Query the scene understanding for specific facts.

        Args:
            image: Input image.
            predicate: Predicate to query.
            *args: Query arguments (use "_" for wildcards).

        Returns:
            Matching facts.
        """
        output = self.process(image)
        reasoner = SymbolicReasoner()
        for obj in output.scene_graph.objects:
            reasoner.add_fact("is_a", f"obj_{obj.id}", obj.label)
        for rel in output.scene_graph.relations:
            reasoner.add_fact(rel.predicate, f"obj_{rel.subject_id}", f"obj_{rel.object_id}")
        for fact in output.inferred_facts:
            reasoner.facts.add(fact)
        return reasoner.query(predicate, *args)
