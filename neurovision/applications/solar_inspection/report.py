"""Inspection report generator for solar panel analysis."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from neurovision.applications.solar_inspection.pipeline import InspectionResult


class ReportGenerator:
    """Generates inspection reports in HTML or JSON format."""

    def generate(
        self,
        result: InspectionResult,
        output_path: str | Path,
        format: str = "html",
        inspector_name: str = "NeuroVision Automated Inspector",
    ) -> Path:
        """Generate an inspection report.

        Args:
            result: InspectionResult from the pipeline.
            output_path: Path to save the report.
            format: "html" or "json".
            inspector_name: Name of inspector/system.

        Returns:
            Path to the generated report.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            return self._generate_json(result, output_path, inspector_name)
        return self._generate_html(result, output_path, inspector_name)

    def _generate_json(
        self, result: InspectionResult, output_path: Path, inspector_name: str
    ) -> Path:
        """Generate JSON report."""
        report = {
            "report_metadata": {
                "generated_at": datetime.now().isoformat(),
                "inspector": inspector_name,
                "format_version": "1.0",
            },
            "summary": result.summary,
            "severity_distribution": result.severity_distribution,
            "findings": [
                {
                    "panel_id": f.panel_id,
                    "defect_type": f.defect_type,
                    "severity": f.severity,
                    "confidence": round(f.confidence, 4),
                    "bbox": f.bbox,
                    "probabilities": f.classification.probabilities,
                    "symbolic_flags": f.symbolic_flags,
                }
                for f in result.findings
            ],
            "recommendations": self._generate_recommendations(result),
        }
        output_path.write_text(json.dumps(report, indent=2))
        return output_path

    def _generate_html(
        self, result: InspectionResult, output_path: Path, inspector_name: str
    ) -> Path:
        """Generate HTML report."""
        severity_colors = {
            "low": "#4CAF50",
            "medium": "#FFC107",
            "high": "#FF9800",
            "critical": "#F44336",
        }

        findings_rows = ""
        for f in result.findings:
            color = severity_colors.get(f.severity, "#999")
            flags = ", ".join(f.symbolic_flags) if f.symbolic_flags else "None"
            findings_rows += f"""
            <tr>
                <td>{f.panel_id}</td>
                <td>{f.defect_type}</td>
                <td style="color: {color}; font-weight: bold;">{f.severity.upper()}</td>
                <td>{f.confidence:.1%}</td>
                <td>{flags}</td>
            </tr>"""

        recommendations = self._generate_recommendations(result)
        rec_list = "\n".join(f"<li>{r}</li>" for r in recommendations)

        severity_dist = result.severity_distribution
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Solar Panel Inspection Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 960px; margin: 0 auto; padding: 20px; color: #333; }}
        h1 {{ color: #1a237e; border-bottom: 3px solid #1a237e; padding-bottom: 10px; }}
        h2 {{ color: #283593; margin-top: 30px; }}
        .summary {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
        .stat {{ background: #f5f5f5; padding: 20px; border-radius: 8px; text-align: center; }}
        .stat .number {{ font-size: 2em; font-weight: bold; color: #1a237e; }}
        .stat .label {{ font-size: 0.9em; color: #666; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 10px 15px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #e8eaf6; color: #1a237e; }}
        tr:hover {{ background: #f5f5f5; }}
        .severity-bar {{ display: flex; gap: 10px; margin: 15px 0; }}
        .severity-item {{ padding: 8px 16px; border-radius: 4px; color: white; }}
        .recommendations {{ background: #fff3e0; padding: 15px 20px; border-radius: 8px; border-left: 4px solid #ff9800; }}
        footer {{ margin-top: 40px; padding-top: 15px; border-top: 1px solid #ddd; color: #999; font-size: 0.85em; }}
    </style>
</head>
<body>
    <h1>Solar Panel Inspection Report</h1>
    <p><strong>Site:</strong> {result.summary.get('site_name', 'Unknown')} |
       <strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')} |
       <strong>Inspector:</strong> {inspector_name}</p>

    <h2>Summary</h2>
    <div class="summary">
        <div class="stat"><div class="number">{result.total_panels}</div><div class="label">Total Panels</div></div>
        <div class="stat"><div class="number">{result.defective_panels}</div><div class="label">Defective Panels</div></div>
        <div class="stat"><div class="number">{len(result.findings)}</div><div class="label">Total Defects</div></div>
        <div class="stat"><div class="number">{result.defect_rate:.1%}</div><div class="label">Defect Rate</div></div>
    </div>

    <h2>Severity Distribution</h2>
    <div class="severity-bar">
        <div class="severity-item" style="background: #4CAF50;">Low: {severity_dist.get('low', 0)}</div>
        <div class="severity-item" style="background: #FFC107; color: #333;">Medium: {severity_dist.get('medium', 0)}</div>
        <div class="severity-item" style="background: #FF9800;">High: {severity_dist.get('high', 0)}</div>
        <div class="severity-item" style="background: #F44336;">Critical: {severity_dist.get('critical', 0)}</div>
    </div>

    <h2>Findings</h2>
    <table>
        <thead><tr><th>Panel ID</th><th>Defect Type</th><th>Severity</th><th>Confidence</th><th>Symbolic Flags</th></tr></thead>
        <tbody>{findings_rows}</tbody>
    </table>

    <h2>Recommendations</h2>
    <div class="recommendations"><ul>{rec_list}</ul></div>

    <footer>
        <p>Generated by NeuroVision Neurosymbolic Inspection Framework v0.1.0</p>
    </footer>
</body>
</html>"""
        output_path.write_text(html)
        return output_path

    def _generate_recommendations(self, result: InspectionResult) -> list[str]:
        """Generate actionable recommendations."""
        recommendations = []
        severity_dist = result.severity_distribution

        if severity_dist.get("critical", 0) > 0:
            recommendations.append(
                f"URGENT: {severity_dist['critical']} critical defect(s) found. "
                "Immediate maintenance required to prevent safety hazards."
            )
        if severity_dist.get("high", 0) > 0:
            recommendations.append(
                f"{severity_dist['high']} high-severity defect(s) detected. "
                "Schedule maintenance within 1-2 weeks."
            )

        # Check for specific defect types
        defect_types = {f.defect_type for f in result.findings}
        if "crack" in defect_types:
            recommendations.append(
                "Cracks detected: inspect panel structural integrity. "
                "Consider replacement if cracks span more than 20% of cell area."
            )
        if "hotspot" in defect_types:
            recommendations.append(
                "Hotspots detected: check for cell mismatch or partial shading. "
                "Use thermal imaging for detailed assessment."
            )
        if "delamination" in defect_types:
            recommendations.append(
                "Delamination detected: moisture ingress risk. "
                "Affected panels may need replacement."
            )
        if "soiling" in defect_types:
            recommendations.append(
                "Soiling detected: schedule panel cleaning. "
                "Consider automated cleaning system for recurring soiling."
            )

        # Check symbolic flags
        flagged_panels = [f for f in result.findings if f.symbolic_flags]
        if flagged_panels:
            recommendations.append(
                f"{len(flagged_panels)} panel(s) flagged by symbolic reasoning "
                "for compound defect patterns requiring expert review."
            )

        if result.defect_rate > 0.2:
            recommendations.append(
                f"High defect rate ({result.defect_rate:.1%}). "
                "Consider system-wide assessment and potential warranty claims."
            )

        if not recommendations:
            recommendations.append("No significant issues found. Continue regular monitoring schedule.")

        return recommendations
