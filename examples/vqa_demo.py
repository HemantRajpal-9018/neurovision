"""Visual Question Answering demo.

Usage:
    python examples/vqa_demo.py --image path/to/image.jpg --question "How many dogs are there?"
"""

from __future__ import annotations

import argparse

from PIL import Image

from neurovision.integration.vqa import VQAEngine


def main():
    parser = argparse.ArgumentParser(description="Visual Question Answering Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--question", type=str, required=True, help="Question about the image")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["neural", "symbolic", "hybrid"],
                        help="Reasoning mode")
    parser.add_argument("--candidates", type=str, nargs="*", help="Optional candidate answers")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    engine = VQAEngine(mode=args.mode)

    print(f"Image: {args.image}")
    print(f"Question: {args.question}")
    print(f"Mode: {args.mode}")
    print("-" * 50)

    answer = engine.answer(image, args.question, args.candidates)

    print(f"Answer: {answer.answer}")
    print(f"Confidence: {answer.confidence:.3f}")
    print(f"Reasoning: {answer.reasoning_type}")
    if answer.explanation:
        print("Explanation:")
        for line in answer.explanation:
            print(f"  - {line}")
    if answer.supporting_facts:
        print("Supporting facts:")
        for fact in answer.supporting_facts:
            print(f"  - {fact}")


if __name__ == "__main__":
    main()
