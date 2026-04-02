"""Tests for integration modules."""

import pytest
import torch

from neurovision.integration.constrained_decoder import ConstrainedDecoder
from neurovision.integration.vqa import VQAEngine


class TestConstrainedDecoder:
    def test_must_include_satisfied(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("has_dog", "must_include", "dog")
        result = decoder.validate_output("A dog is sitting on the grass.")
        assert "has_dog" in result.constraints_satisfied
        assert result.all_satisfied

    def test_must_include_violated(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("has_dog", "must_include", "dog")
        result = decoder.validate_output("A cat is sleeping.")
        assert "has_dog" in result.constraints_violated
        assert not result.all_satisfied

    def test_must_not_include(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("no_unicorn", "must_not_include", "unicorn")
        result = decoder.validate_output("A normal scene.")
        assert result.all_satisfied

    def test_must_not_include_violated(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("no_unicorn", "must_not_include", "unicorn")
        result = decoder.validate_output("A unicorn appears.")
        assert not result.all_satisfied

    def test_format_constraint(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("ends_period", "format", lambda t: t.endswith("."))
        result = decoder.validate_output("This is a sentence.")
        assert result.all_satisfied

    def test_logical_constraint(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint(
            "dog_exists", "logical", {"predicate": "exists", "object": "dog"}
        )
        result = decoder.validate_output("The dog runs.")
        assert result.all_satisfied

    def test_constrained_rerank(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("has_cat", "must_include", "cat")

        candidates = ["A dog runs.", "A cat sleeps.", "A bird flies."]
        results = decoder.constrained_rerank(candidates)
        assert results[0].text == "A cat sleeps."

    def test_visual_constraints(self):
        decoder = ConstrainedDecoder()
        decoder.add_visual_constraints(
            detected_objects=["car", "person"],
            scene_relations=[("person", "near", "car")],
        )
        assert len(decoder.constraints) == 3  # 2 objects + 1 relation

    def test_clear_constraints(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("test", "must_include", "word")
        decoder.clear_constraints()
        assert len(decoder.constraints) == 0

    def test_multiple_constraints(self):
        decoder = ConstrainedDecoder()
        decoder.add_constraint("has_a", "must_include", "cat")
        decoder.add_constraint("has_b", "must_include", "dog")
        decoder.add_constraint("no_c", "must_not_include", "unicorn")

        result = decoder.validate_output("A cat and dog play together.")
        assert result.all_satisfied
        assert result.score == 1.0


class TestVQAEngine:
    def test_classify_question_count(self):
        engine = VQAEngine()
        assert engine.classify_question("How many dogs are there?") == "count"

    def test_classify_question_spatial(self):
        engine = VQAEngine()
        assert engine.classify_question("Where is the cat?") == "spatial"

    def test_classify_question_existence(self):
        engine = VQAEngine()
        assert engine.classify_question("Is there a car in the image?") == "existence"

    def test_classify_question_attribute(self):
        engine = VQAEngine()
        assert engine.classify_question("What color is the ball?") == "attribute"

    def test_classify_question_general(self):
        engine = VQAEngine()
        assert engine.classify_question("Describe the image.") == "general"

    def test_classify_question_comparison(self):
        engine = VQAEngine()
        assert engine.classify_question("Which object is bigger?") == "comparison"
