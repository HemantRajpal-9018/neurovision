"""Visualization utilities for neurosymbolic outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Visualizer:
    """Visualization tools for perception and reasoning outputs."""

    # Color palette for detections
    COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    ]

    @staticmethod
    def draw_detections(
        image: Image.Image,
        detections: list[dict],
        show_labels: bool = True,
        show_confidence: bool = True,
        line_width: int = 2,
    ) -> Image.Image:
        """Draw bounding boxes on an image.

        Args:
            image: Input PIL image.
            detections: List of dicts with 'bbox', 'label', 'confidence'.
            show_labels: Show class labels.
            show_confidence: Show confidence scores.
            line_width: Box line width.

        Returns:
            Image with drawn detections.
        """
        img = image.copy()
        draw = ImageDraw.Draw(img)

        for i, det in enumerate(detections):
            color = Visualizer.COLORS[i % len(Visualizer.COLORS)]
            bbox = det["bbox"]
            draw.rectangle(bbox, outline=color, width=line_width)

            if show_labels or show_confidence:
                parts = []
                if show_labels and "label" in det:
                    parts.append(det["label"])
                if show_confidence and "confidence" in det:
                    parts.append(f"{det['confidence']:.2f}")
                label = " ".join(parts)
                draw.text((bbox[0], bbox[1] - 12), label, fill=color)

        return img

    @staticmethod
    def draw_scene_graph(
        image: Image.Image,
        objects: list[dict],
        relations: list[tuple[str, str, str]],
        line_width: int = 2,
    ) -> Image.Image:
        """Draw scene graph overlay on an image.

        Args:
            image: Input PIL image.
            objects: List of object dicts with 'label' and 'bbox'.
            relations: List of (subject, predicate, object) triples.
            line_width: Line width for connections.

        Returns:
            Image with scene graph overlay.
        """
        img = image.copy()
        draw = ImageDraw.Draw(img)

        # Draw object boxes
        obj_centers = {}
        for i, obj in enumerate(objects):
            color = Visualizer.COLORS[i % len(Visualizer.COLORS)]
            bbox = obj["bbox"]
            draw.rectangle(bbox, outline=color, width=line_width)
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            obj_centers[obj["label"]] = (cx, cy)
            draw.text((bbox[0], bbox[1] - 12), obj["label"], fill=color)

        # Draw relation lines
        for subj, pred, obj in relations:
            if subj in obj_centers and obj in obj_centers:
                p1 = obj_centers[subj]
                p2 = obj_centers[obj]
                mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
                draw.line([p1, p2], fill=(200, 200, 200), width=1)
                draw.text(mid, pred, fill=(255, 255, 255))

        return img

    @staticmethod
    def create_anomaly_heatmap(
        image: Image.Image,
        anomaly_map: np.ndarray,
        alpha: float = 0.5,
        colormap: str = "jet",
    ) -> Image.Image:
        """Overlay an anomaly heatmap on an image.

        Args:
            image: Input PIL image.
            anomaly_map: (H, W) anomaly scores normalized to [0, 1].
            alpha: Overlay transparency.
            colormap: Matplotlib colormap name.

        Returns:
            Image with heatmap overlay.
        """
        try:
            import matplotlib.cm as cm

            cmap = cm.get_cmap(colormap)
        except ImportError:
            # Fallback: simple red overlay
            h, w = anomaly_map.shape
            heatmap = np.zeros((h, w, 3), dtype=np.uint8)
            heatmap[:, :, 0] = (anomaly_map * 255).astype(np.uint8)
            heatmap_img = Image.fromarray(heatmap).resize(image.size)
            return Image.blend(image, heatmap_img, alpha)

        colored = (cmap(anomaly_map)[:, :, :3] * 255).astype(np.uint8)
        heatmap_img = Image.fromarray(colored).resize(image.size)
        return Image.blend(image.convert("RGB"), heatmap_img, alpha)

    @staticmethod
    def create_concept_activation_chart(
        concept_names: list[str],
        activations: list[float],
        title: str = "Concept Activations",
        output_path: Optional[str | Path] = None,
    ) -> Optional[Image.Image]:
        """Create a bar chart of concept activations.

        Args:
            concept_names: Names of concepts.
            activations: Activation values.
            title: Chart title.
            output_path: Optional path to save.

        Returns:
            PIL image of the chart, or None if matplotlib unavailable.
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None

        fig, ax = plt.subplots(figsize=(10, max(4, len(concept_names) * 0.3)))
        sorted_pairs = sorted(zip(activations, concept_names), reverse=True)
        vals, names = zip(*sorted_pairs) if sorted_pairs else ([], [])

        colors = ["#2196F3" if v > 0.5 else "#90CAF9" for v in vals]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel("Activation")
        ax.set_title(title)
        ax.set_xlim(0, 1)
        plt.tight_layout()

        if output_path:
            fig.savefig(str(output_path), dpi=150, bbox_inches="tight")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(fig)
        return Image.fromarray(buf)

    @staticmethod
    def create_scene_graph_diagram(
        objects: list[dict],
        relations: list[tuple[str, str, str]],
        output_path: Optional[str | Path] = None,
    ) -> Optional[Image.Image]:
        """Create a standalone scene graph diagram using networkx.

        Args:
            objects: List of object dicts with 'label'.
            relations: (subject, predicate, object) triples.
            output_path: Optional save path.

        Returns:
            PIL image of the graph diagram.
        """
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError:
            return None

        G = nx.DiGraph()
        for obj in objects:
            G.add_node(obj["label"])
        for subj, pred, obj in relations:
            G.add_edge(subj, obj, label=pred)

        fig, ax = plt.subplots(figsize=(12, 8))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#bbdefb", node_size=800)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=9)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#666", arrows=True, arrowsize=15)
        edge_labels = nx.get_edge_attributes(G, "label")
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=7)
        ax.set_title("Scene Graph")
        plt.tight_layout()

        if output_path:
            fig.savefig(str(output_path), dpi=150, bbox_inches="tight")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(fig)
        return Image.fromarray(buf)
