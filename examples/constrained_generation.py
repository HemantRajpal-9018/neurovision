"""Constrained generation demo: visual description with logical constraints.

Usage:
    python examples/constrained_generation.py --image path/to/image.jpg
"""

from __future__ import annotations

import argparse

from PIL import Image

from neurovision.integration.constrained_decoder import ConstrainedDecoder
from neurovision.integration.neuro_symbolic import NeuroSymbolicPipeline


def main():
    parser = argparse.ArgumentParser(description="Constrained Generation Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")

    # Step 1: Analyze the scene
    pipeline = NeuroSymbolicPipeline()
    result = pipeline.process(image)
    sg = result.scene_graph

    print(f"Scene: {sg.num_objects} objects, {sg.num_relations} relations")
    print()

    # Step 2: Set up constrained decoder
    decoder = ConstrainedDecoder()

    # Add visual constraints from the scene
    detected_objects = [obj.label for obj in sg.objects]
    scene_relations = sg.to_triples()
    decoder.add_visual_constraints(detected_objects, scene_relations)

    # Add custom constraints
    decoder.add_constraint("no_hallucination", "must_not_include", ["unicorn", "dragon", "alien"])
    decoder.add_constraint("mentions_object", "must_include", detected_objects[:3])

    # Step 3: Validate candidate descriptions
    candidates = [
        f"An image showing {', '.join(detected_objects[:5])}.",
        f"A scene with {detected_objects[0] if detected_objects else 'objects'} and other items.",
        "A completely empty room with nothing in it.",
        "A magical scene with unicorns and dragons.",
    ]

    print("Evaluating candidate descriptions:")
    print("-" * 50)

    results = decoder.constrained_rerank(candidates)
    for i, res in enumerate(results):
        status = "PASS" if res.all_satisfied else "FAIL"
        print(f"\n[{i+1}] {status} (score: {res.score:.3f})")
        print(f"    Text: {res.text}")
        if res.constraints_violated:
            print(f"    Violated: {', '.join(res.constraints_violated)}")

    print(f"\nBest description: {results[0].text}")


if __name__ == "__main__":
    main()
