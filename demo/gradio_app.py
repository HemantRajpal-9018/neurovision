"""Gradio web demo for NeuroVision interactive analysis.

Usage:
    python demo/gradio_app.py
"""

from __future__ import annotations

import json
from typing import Optional


def create_demo():
    """Create the Gradio interface."""
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Install Gradio: `pip install gradio>=4.0`")

    from PIL import Image

    # Lazy-loaded pipelines
    _pipeline = {}

    def get_pipeline():
        if "ns" not in _pipeline:
            from neurovision.integration.neuro_symbolic import NeuroSymbolicPipeline
            _pipeline["ns"] = NeuroSymbolicPipeline()
        return _pipeline["ns"]

    def get_vqa():
        if "vqa" not in _pipeline:
            from neurovision.integration.vqa import VQAEngine
            _pipeline["vqa"] = VQAEngine(mode="hybrid")
        return _pipeline["vqa"]

    def get_solar():
        if "solar" not in _pipeline:
            from neurovision.applications.solar_inspection.pipeline import SolarInspectionPipeline
            _pipeline["solar"] = SolarInspectionPipeline()
        return _pipeline["solar"]

    def analyze_scene(image: Image.Image) -> tuple[str, str]:
        """Analyze a scene and return objects + relations."""
        if image is None:
            return "No image provided.", ""
        pipeline = get_pipeline()
        result = pipeline.process(image)
        sg = result.scene_graph

        objects_text = f"**Detected {sg.num_objects} objects:**\n\n"
        for obj in sg.objects:
            objects_text += f"- {obj.label} (confidence: {obj.confidence:.2f})\n"

        relations_text = f"**{sg.num_relations} relations found:**\n\n"
        for triple in sg.to_triples()[:20]:
            relations_text += f"- {triple[0]} --{triple[1]}--> {triple[2]}\n"

        if result.inferred_facts:
            relations_text += f"\n**Inferred {len(result.inferred_facts)} new facts:**\n\n"
            for fact in result.inferred_facts[:10]:
                relations_text += f"- {fact}\n"

        return objects_text, relations_text

    def answer_question(image: Image.Image, question: str) -> str:
        """Answer a visual question."""
        if image is None:
            return "Please upload an image first."
        if not question.strip():
            return "Please enter a question."
        vqa = get_vqa()
        answer = vqa.answer(image, question)
        result = f"**Answer:** {answer.answer}\n\n"
        result += f"**Confidence:** {answer.confidence:.3f}\n\n"
        result += f"**Reasoning:** {answer.reasoning_type}\n\n"
        if answer.explanation:
            result += "**Explanation:**\n"
            for line in answer.explanation:
                result += f"- {line}\n"
        return result

    def inspect_solar(image: Image.Image) -> tuple[str, str]:
        """Run solar panel inspection."""
        if image is None:
            return "No image provided.", ""
        solar = get_solar()
        result = solar.inspect(image)

        summary = f"""**Inspection Summary:**

- Total panels: {result.total_panels}
- Defective panels: {result.defective_panels}
- Defect rate: {result.defect_rate:.1%}
- Total defects: {len(result.findings)}
"""

        severity = result.severity_distribution
        summary += f"\n**Severity Distribution:**\n"
        for level, count in severity.items():
            summary += f"- {level.capitalize()}: {count}\n"

        findings_text = ""
        if result.findings:
            findings_text = "**Detailed Findings:**\n\n"
            for f in result.findings:
                flags = f" [Flags: {', '.join(f.symbolic_flags)}]" if f.symbolic_flags else ""
                findings_text += f"- Panel {f.panel_id}: **{f.defect_type}** ({f.severity}) - {f.confidence:.1%}{flags}\n"
        else:
            findings_text = "No defects found."

        return summary, findings_text

    # Build Gradio interface
    with gr.Blocks(title="NeuroVision - Neurosymbolic Vision Framework", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # NeuroVision: Neurosymbolic Vision Framework
            Combining deep learning perception with symbolic reasoning for interpretable visual understanding.
            """
        )

        with gr.Tab("Scene Understanding"):
            with gr.Row():
                scene_image = gr.Image(type="pil", label="Upload Image")
            scene_btn = gr.Button("Analyze Scene", variant="primary")
            with gr.Row():
                scene_objects = gr.Markdown(label="Detected Objects")
                scene_relations = gr.Markdown(label="Relations & Inferences")
            scene_btn.click(analyze_scene, inputs=[scene_image], outputs=[scene_objects, scene_relations])

        with gr.Tab("Visual Q&A"):
            with gr.Row():
                vqa_image = gr.Image(type="pil", label="Upload Image")
                with gr.Column():
                    vqa_question = gr.Textbox(label="Question", placeholder="How many people are there?")
                    vqa_btn = gr.Button("Ask", variant="primary")
            vqa_answer = gr.Markdown(label="Answer")
            vqa_btn.click(answer_question, inputs=[vqa_image, vqa_question], outputs=[vqa_answer])

        with gr.Tab("Solar Inspection"):
            with gr.Row():
                solar_image = gr.Image(type="pil", label="Upload Drone Image")
            solar_btn = gr.Button("Run Inspection", variant="primary")
            with gr.Row():
                solar_summary = gr.Markdown(label="Summary")
                solar_findings = gr.Markdown(label="Findings")
            solar_btn.click(inspect_solar, inputs=[solar_image], outputs=[solar_summary, solar_findings])

        gr.Markdown(
            """
            ---
            *Powered by NeuroVision v0.1.0 | CLIP + YOLO + SAM + Z3 Symbolic Reasoning*
            """
        )

    return demo


def main():
    demo = create_demo()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
