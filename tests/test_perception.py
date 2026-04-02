"""Tests for perception modules."""

import numpy as np
import pytest
import torch
from PIL import Image

from neurovision.perception.concept_bottleneck import ConceptBottleneckModel
from neurovision.perception.scene_graph import (
    SceneGraph,
    SceneGraphGenerator,
    SceneObject,
    SceneRelation,
)


@pytest.fixture
def dummy_image():
    """Create a dummy test image."""
    return Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))


@pytest.fixture
def dummy_features():
    """Create dummy feature vectors."""
    return torch.randn(4, 768)


class TestConceptBottleneckModel:
    def test_forward_shape(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        output = model(dummy_features)
        assert output.predictions.shape == (4, 5)
        assert output.concept_activations.shape == (4, 10)
        assert output.concept_contributions.shape == (4, 10, 5)

    def test_predicted_classes(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        output = model(dummy_features)
        classes = output.predicted_classes
        assert classes.shape == (4,)
        assert all(0 <= c < 5 for c in classes)

    def test_concept_intervention(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        output_original = model(dummy_features)
        output_intervened = model.intervene(dummy_features, concept_index=0, value=1.0)
        # Intervention should change the output
        assert not torch.allclose(output_original.predictions, output_intervened.predictions)

    def test_explain_prediction(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        explanations = model.explain_prediction(dummy_features, top_k=3)
        assert len(explanations) == 4
        for exp in explanations:
            assert "predicted_class" in exp
            assert "confidence" in exp
            assert "top_concepts" in exp
            assert len(exp["top_concepts"]) == 3

    def test_compute_loss(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        concept_labels = torch.randint(0, 2, (4, 10)).float()
        class_labels = torch.randint(0, 5, (4,))
        losses = model.compute_loss(dummy_features, concept_labels, class_labels)
        assert "total" in losses
        assert "concept" in losses
        assert "class" in losses
        assert losses["total"].requires_grad

    def test_concept_overrides(self, dummy_features):
        model = ConceptBottleneckModel(
            feature_dim=768, num_concepts=10, num_classes=5
        )
        overrides = torch.ones(4, 10)
        output = model(dummy_features, concept_overrides=overrides)
        assert output.predictions.shape == (4, 5)


class TestSceneGraph:
    def test_scene_graph_basic(self):
        objects = [
            SceneObject(id=0, label="dog", bbox=[10, 10, 50, 50], confidence=0.9),
            SceneObject(id=1, label="cat", bbox=[60, 60, 100, 100], confidence=0.8),
        ]
        relations = [
            SceneRelation(subject_id=0, object_id=1, predicate="near", confidence=0.7),
        ]
        sg = SceneGraph(objects=objects, relations=relations, image_size=(200, 200))

        assert sg.num_objects == 2
        assert sg.num_relations == 1

    def test_to_triples(self):
        objects = [
            SceneObject(id=0, label="person", bbox=[0, 0, 50, 50], confidence=0.9),
            SceneObject(id=1, label="chair", bbox=[60, 60, 100, 100], confidence=0.8),
        ]
        relations = [
            SceneRelation(subject_id=0, object_id=1, predicate="on_top_of", confidence=0.7),
        ]
        sg = SceneGraph(objects=objects, relations=relations)
        triples = sg.to_triples()
        assert triples == [("person", "on_top_of", "chair")]

    def test_get_object(self):
        objects = [
            SceneObject(id=0, label="dog", bbox=[10, 10, 50, 50], confidence=0.9),
        ]
        sg = SceneGraph(objects=objects, relations=[])
        assert sg.get_object(0).label == "dog"
        assert sg.get_object(99) is None

    def test_to_dict(self):
        objects = [
            SceneObject(id=0, label="cat", bbox=[0, 0, 50, 50], confidence=0.9),
        ]
        relations = [
            SceneRelation(subject_id=0, object_id=0, predicate="near", confidence=0.5),
        ]
        sg = SceneGraph(objects=objects, relations=relations)
        d = sg.to_dict()
        assert "objects" in d
        assert "relations" in d
        assert len(d["objects"]) == 1
        assert d["objects"][0]["label"] == "cat"

    def test_get_relations_for(self):
        objects = [
            SceneObject(id=0, label="a", bbox=[0, 0, 1, 1], confidence=1.0),
            SceneObject(id=1, label="b", bbox=[2, 2, 3, 3], confidence=1.0),
        ]
        relations = [
            SceneRelation(subject_id=0, object_id=1, predicate="near", confidence=0.8),
        ]
        sg = SceneGraph(objects=objects, relations=relations)
        assert len(sg.get_relations_for(0)) == 1
        assert len(sg.get_relations_for(1)) == 1
        assert len(sg.get_relations_for(99)) == 0
