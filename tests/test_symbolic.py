"""Tests for symbolic reasoning modules."""

import pytest
import torch

from neurovision.symbolic.grounding import DifferentiableLogic, SymGround
from neurovision.symbolic.knowledge_base import KnowledgeBase
from neurovision.symbolic.reasoner import Fact, SymbolicReasoner
from neurovision.symbolic.rules import RuleEngine


class TestSymbolicReasoner:
    def test_add_fact(self):
        r = SymbolicReasoner()
        fact = r.add_fact("is_a", "fido", "dog")
        assert fact.predicate == "is_a"
        assert fact.args == ("fido", "dog")
        assert fact in r.facts

    def test_query(self):
        r = SymbolicReasoner()
        r.add_fact("is_a", "fido", "dog")
        r.add_fact("is_a", "kitty", "cat")

        results = r.query("is_a", "_", "dog")
        assert len(results) == 1
        assert results[0].args[0] == "fido"

    def test_query_wildcard(self):
        r = SymbolicReasoner()
        r.add_fact("color", "ball", "red")
        r.add_fact("color", "car", "blue")
        results = r.query("color", "_", "_")
        assert len(results) == 2

    def test_forward_chain(self):
        r = SymbolicReasoner()
        r.add_fact("is_a", "fido", "dog")
        r.add_fact("is_a", "dog", "animal")
        r.add_rule(
            "transitivity",
            [("is_a", "?x", "?y"), ("is_a", "?y", "?z")],
            ("is_a", "?x", "?z"),
        )
        new_facts = r.forward_chain()
        assert any(f.predicate == "is_a" and f.args == ("fido", "animal") for f in new_facts)

    def test_backward_chain(self):
        r = SymbolicReasoner()
        r.add_fact("parent", "alice", "bob")
        r.add_fact("parent", "bob", "charlie")
        r.add_rule(
            "grandparent",
            [("parent", "?x", "?y"), ("parent", "?y", "?z")],
            ("grandparent", "?x", "?z"),
        )
        result = r.backward_chain("grandparent", "alice", "charlie")
        assert result.satisfied

    def test_backward_chain_fail(self):
        r = SymbolicReasoner()
        r.add_fact("parent", "alice", "bob")
        result = r.backward_chain("parent", "bob", "alice")
        assert not result.satisfied

    def test_clear(self):
        r = SymbolicReasoner()
        r.add_fact("test", "a")
        r.add_rule("rule1", [("test", "?x")], ("derived", "?x"))
        r.clear()
        assert len(r.facts) == 0
        assert len(r.rules) == 0


class TestKnowledgeBase:
    def test_add_concept(self):
        kb = KnowledgeBase()
        c = kb.add_concept("dog", "animal")
        assert c.name == "dog"
        assert "dog" in kb.concepts

    def test_concept_hierarchy(self):
        kb = KnowledgeBase()
        kb.add_concept("animal", "living_thing")
        kb.add_concept("dog", "animal", parent="animal")
        assert kb.is_a("dog", "animal")

    def test_add_relation(self):
        kb = KnowledgeBase()
        rel = kb.add_relation("near", "object", "object", symmetric=True)
        assert rel.symmetric

    def test_build_visual_domain(self):
        kb = KnowledgeBase()
        kb.build_visual_domain()
        assert "person" in kb.concepts
        assert "above" in kb.relations
        assert kb.relations["near"].symmetric

    def test_get_concepts_by_category(self):
        kb = KnowledgeBase()
        kb.add_concept("dog", "animal")
        kb.add_concept("cat", "animal")
        kb.add_concept("car", "vehicle")
        assert len(kb.get_concepts_by_category("animal")) == 2
        assert len(kb.get_concepts_by_category("vehicle")) == 1

    def test_infer(self):
        kb = KnowledgeBase()
        kb.build_visual_domain()
        kb.assert_fact("above", "bird", "table")
        new_facts = kb.infer()
        # Should derive inverse relations
        assert any(f.predicate == "not_below" for f in new_facts)


class TestRuleEngine:
    def test_load_spatial_rules(self):
        engine = RuleEngine()
        engine.load_spatial_rules()
        assert len(engine.templates) > 0
        assert "above_inverse" in engine.templates

    def test_load_scene_rules(self):
        engine = RuleEngine()
        engine.load_scene_rules()
        assert "person_sitting" in engine.templates

    def test_load_solar_rules(self):
        engine = RuleEngine()
        engine.load_solar_inspection_rules()
        assert "crack_severity" in engine.templates

    def test_spatial_inference(self):
        engine = RuleEngine()
        engine.load_spatial_rules()
        engine.reasoner.add_fact("above", "bird", "table")
        new_facts = engine.infer_all()
        assert any(f.predicate == "below" and f.args == ("table", "bird") for f in new_facts)

    def test_prove(self):
        engine = RuleEngine()
        engine.load_spatial_rules()
        engine.reasoner.add_fact("inside", "cat", "box")
        engine.infer_all()
        assert engine.prove("near", "cat", "box")


class TestDifferentiableLogic:
    def test_fuzzy_and(self):
        a = torch.tensor(0.8)
        b = torch.tensor(0.6)
        result = DifferentiableLogic.fuzzy_and(a, b)
        assert abs(result.item() - 0.48) < 1e-5

    def test_fuzzy_or(self):
        a = torch.tensor(0.8)
        b = torch.tensor(0.6)
        result = DifferentiableLogic.fuzzy_or(a, b)
        expected = 0.8 + 0.6 - 0.8 * 0.6
        assert abs(result.item() - expected) < 1e-5

    def test_fuzzy_not(self):
        a = torch.tensor(0.7)
        result = DifferentiableLogic.fuzzy_not(a)
        assert abs(result.item() - 0.3) < 1e-5

    def test_fuzzy_implies(self):
        a = torch.tensor(1.0)
        b = torch.tensor(0.0)
        result = DifferentiableLogic.fuzzy_implies(a, b)
        assert abs(result.item() - 0.0) < 1e-5

    def test_identity_laws(self):
        a = torch.tensor(0.5)
        one = torch.tensor(1.0)
        zero = torch.tensor(0.0)
        assert abs(DifferentiableLogic.fuzzy_and(a, one).item() - 0.5) < 1e-5
        assert abs(DifferentiableLogic.fuzzy_or(a, zero).item() - 0.5) < 1e-5


class TestSymGround:
    def test_forward_shape(self):
        model = SymGround(feature_dim=128, num_symbols=20, num_constraints=5)
        features = torch.randn(4, 128)
        output = model(features)
        assert output.grounded_symbols.shape == (4, 20)
        assert output.symbol_logits.shape == (4, 20)

    def test_hard_grounding(self):
        model = SymGround(feature_dim=128, num_symbols=20, num_constraints=5)
        features = torch.randn(4, 128)
        output = model(features, hard=True)
        assert output.grounded_symbols.shape == (4, 20)

    def test_compute_loss_supervised(self):
        model = SymGround(feature_dim=128, num_symbols=20, num_constraints=5)
        features = torch.randn(4, 128)
        targets = torch.randint(0, 2, (4, 20)).float()
        loss = model.compute_loss(features, targets)
        assert "total" in loss
        assert "grounding" in loss
        assert "constraint" in loss
        assert loss["total"].requires_grad

    def test_compute_loss_unsupervised(self):
        model = SymGround(feature_dim=128, num_symbols=20, num_constraints=5)
        features = torch.randn(4, 128)
        loss = model.compute_loss(features)
        assert loss["total"].requires_grad
