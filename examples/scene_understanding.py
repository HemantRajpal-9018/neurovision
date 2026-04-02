"""Scene understanding demo with neurosymbolic pipeline.

Usage:
    python examples/scene_understanding.py --image path/to/image.jpg
"""

from __future__ import annotations

import argparse
import json

from PIL import Image

from neurovision.integration.neuro_symbolic import NeuroSymbolicPipeline


def main():
    parser = argparse.ArgumentParser(description="Scene Understanding Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--confidence", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--output-json", type=str, help="Optional: save scene graph as JSON")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    pipeline = NeuroSymbolicPipeline()

    print(f"Analyzing: {args.image}")
    print("-" * 50)

    result = pipeline.process(image, confidence_threshold=args.confidence)

    # Scene graph info
    sg = result.scene_graph
    print(f"Objects detected: {sg.num_objects}")
    for obj in sg.objects:
        print(f"  [{obj.id}] {obj.label} (confidence: {obj.confidence:.2f})")

    print(f"\nRelations: {sg.num_relations}")
    for triple in sg.to_triples()[:20]:
        print(f"  {triple[0]} --{triple[1]}--> {triple[2]}")

    # Inferred facts
    if result.inferred_facts:
        print(f"\nInferred facts ({len(result.inferred_facts)}):")
        for fact in result.inferred_facts[:10]:
            print(f"  {fact}")

    # Reasoning log
    if result.reasoning_log:
        print("\nReasoning log:")
        for entry in result.reasoning_log:
            print(f"  {entry}")

    # Save JSON if requested
    if args.output_json:
        data = {
            "scene_graph": sg.to_dict(),
            "inferred_facts": [str(f) for f in result.inferred_facts],
            "reasoning_log": result.reasoning_log,
        }
        with open(args.output_json, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nScene graph saved to: {args.output_json}")


if __name__ == "__main__":
    main()
