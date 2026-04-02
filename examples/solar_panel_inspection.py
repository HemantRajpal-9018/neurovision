"""Solar panel inspection demo.

Usage:
    python examples/solar_panel_inspection.py --image path/to/drone_image.jpg --output report.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from neurovision.applications.solar_inspection.pipeline import SolarInspectionPipeline


def main():
    parser = argparse.ArgumentParser(description="Solar Panel Inspection Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to drone image")
    parser.add_argument("--output", type=str, default="inspection_report.html",
                        help="Output report path")
    parser.add_argument("--format", type=str, default="html", choices=["html", "json"],
                        help="Report format")
    parser.add_argument("--site", type=str, default="Solar Installation",
                        help="Site name for the report")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    pipeline = SolarInspectionPipeline()

    print(f"Inspecting: {args.image}")
    print(f"Site: {args.site}")
    print("-" * 50)

    result = pipeline.inspect_and_report(
        image,
        output_path=args.output,
        site_name=args.site,
        report_format=args.format,
    )

    print(f"Total panels detected: {result.total_panels}")
    print(f"Defective panels: {result.defective_panels}")
    print(f"Defect rate: {result.defect_rate:.1%}")
    print(f"Total defects: {len(result.findings)}")
    print()

    severity_dist = result.severity_distribution
    print("Severity distribution:")
    for level, count in severity_dist.items():
        print(f"  {level}: {count}")

    if result.findings:
        print("\nFindings:")
        for f in result.findings:
            flags = f" [Flags: {', '.join(f.symbolic_flags)}]" if f.symbolic_flags else ""
            print(f"  Panel {f.panel_id}: {f.defect_type} ({f.severity}) - {f.confidence:.1%}{flags}")

    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
