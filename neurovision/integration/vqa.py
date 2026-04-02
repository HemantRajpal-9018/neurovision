"""Visual Question Answering combining visual features and symbolic reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class VQAAnswer:
    """A VQA answer with explanation."""

    answer: str
    confidence: float
    reasoning_type: str  # "neural", "symbolic", or "hybrid"
    explanation: list[str] = field(default_factory=list)
    supporting_facts: list[str] = field(default_factory=list)


class QuestionEncoder(nn.Module):
    """Encodes questions into feature vectors."""

    def __init__(self, vocab_size: int = 30000, embed_dim: int = 300, hidden_dim: int = 512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.output_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embedding(token_ids)
        output, (h, _) = self.lstm(embeds)
        h = torch.cat([h[0], h[1]], dim=-1)
        return self.output_proj(h)


class MultimodalFusion(nn.Module):
    """Fuses visual and question features for VQA."""

    def __init__(self, visual_dim: int = 768, question_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.question_proj = nn.Linear(question_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self, visual_features: torch.Tensor, question_features: torch.Tensor
    ) -> torch.Tensor:
        v = self.visual_proj(visual_features)
        q = self.question_proj(question_features)
        if v.dim() == 2:
            v = v.unsqueeze(1)
        if q.dim() == 2:
            q = q.unsqueeze(1)
        attended, _ = self.attention(q, v, v)
        fused = torch.cat([attended.squeeze(1), q.squeeze(1)], dim=-1)
        return self.fusion(fused)


class VQAEngine:
    """Visual Question Answering engine.

    Supports three reasoning modes:
    - Neural: CLIP-based similarity matching
    - Symbolic: Rule-based reasoning over scene graphs
    - Hybrid: Combines both for robust answers

    The hybrid approach first tries symbolic reasoning for structured
    questions (counting, spatial, comparison) and falls back to
    neural matching for others.
    """

    QUESTION_TYPES = {
        "count": ["how many", "count", "number of"],
        "spatial": ["where", "left", "right", "above", "below", "next to", "near"],
        "existence": ["is there", "are there", "do you see", "can you see"],
        "attribute": ["what color", "what shape", "what size", "what kind"],
        "comparison": ["bigger", "smaller", "more", "fewer", "taller", "shorter"],
        "action": ["what is", "doing", "activity"],
    }

    def __init__(
        self,
        mode: str = "hybrid",
        device: Optional[str] = None,
    ):
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._clip = None
        self._pipeline = None

    def _get_clip(self):
        if self._clip is None:
            from neurovision.models.clip_wrapper import CLIPWrapper

            self._clip = CLIPWrapper(device=self.device)
        return self._clip

    def _get_pipeline(self):
        if self._pipeline is None:
            from neurovision.integration.neuro_symbolic import NeuroSymbolicPipeline

            self._pipeline = NeuroSymbolicPipeline(device=self.device)
        return self._pipeline

    def classify_question(self, question: str) -> str:
        """Classify question type for routing."""
        q_lower = question.lower()
        for qtype, keywords in self.QUESTION_TYPES.items():
            if any(kw in q_lower for kw in keywords):
                return qtype
        return "general"

    def answer(
        self,
        image: Image.Image,
        question: str,
        candidate_answers: Optional[list[str]] = None,
    ) -> VQAAnswer:
        """Answer a visual question about an image.

        Args:
            image: Input PIL image.
            question: Natural language question.
            candidate_answers: Optional answer candidates for closed-set VQA.

        Returns:
            VQAAnswer with answer and explanation.
        """
        qtype = self.classify_question(question)

        if self.mode == "symbolic" or (self.mode == "hybrid" and qtype in ("count", "spatial", "existence")):
            try:
                return self._answer_symbolic(image, question, qtype)
            except Exception:
                if self.mode == "hybrid":
                    pass
                else:
                    return VQAAnswer(
                        answer="Unable to determine",
                        confidence=0.0,
                        reasoning_type="symbolic",
                        explanation=["Symbolic reasoning failed"],
                    )

        return self._answer_neural(image, question, candidate_answers)

    def _answer_neural(
        self,
        image: Image.Image,
        question: str,
        candidate_answers: Optional[list[str]] = None,
    ) -> VQAAnswer:
        """Answer using CLIP similarity."""
        clip = self._get_clip()

        if candidate_answers:
            prompts = [f"{question} {a}" for a in candidate_answers]
            output = clip.compute_similarity([image], prompts)
            probs = output.similarity[0]
            best_idx = probs.argmax().item()
            return VQAAnswer(
                answer=candidate_answers[best_idx],
                confidence=float(probs[best_idx]),
                reasoning_type="neural",
                explanation=[f"CLIP similarity: {candidate_answers[best_idx]} ({probs[best_idx]:.3f})"],
            )

        # Open-ended: use common answer templates
        common_answers = ["yes", "no", "one", "two", "three", "several", "many",
                          "left", "right", "top", "bottom", "center"]
        prompts = [f"{question} {a}" for a in common_answers]
        output = clip.compute_similarity([image], prompts)
        probs = output.similarity[0]
        best_idx = probs.argmax().item()
        return VQAAnswer(
            answer=common_answers[best_idx],
            confidence=float(probs[best_idx]),
            reasoning_type="neural",
            explanation=[f"Best match: {common_answers[best_idx]}"],
        )

    def _answer_symbolic(
        self,
        image: Image.Image,
        question: str,
        qtype: str,
    ) -> VQAAnswer:
        """Answer using symbolic reasoning over scene graph."""
        pipeline = self._get_pipeline()
        output = pipeline.process(image)
        sg = output.scene_graph

        explanation = []
        q_lower = question.lower()

        if qtype == "count":
            # Count objects matching query
            target = self._extract_target(q_lower)
            count = sum(1 for o in sg.objects if target in o.label.lower())
            explanation.append(f"Found {count} objects matching '{target}'")
            return VQAAnswer(
                answer=str(count),
                confidence=0.8 if count > 0 else 0.5,
                reasoning_type="symbolic",
                explanation=explanation,
                supporting_facts=[str(f) for f in output.inferred_facts[:5]],
            )

        elif qtype == "existence":
            target = self._extract_target(q_lower)
            exists = any(target in o.label.lower() for o in sg.objects)
            answer = "yes" if exists else "no"
            explanation.append(f"Object '{target}' {'found' if exists else 'not found'} in scene")
            return VQAAnswer(
                answer=answer,
                confidence=0.85 if exists else 0.7,
                reasoning_type="symbolic",
                explanation=explanation,
            )

        elif qtype == "spatial":
            triples = sg.to_triples()
            explanation.append(f"Scene has {len(triples)} spatial relations")
            relevant = [t for t in triples if any(w in question.lower() for w in [t[0].lower(), t[2].lower()])]
            if relevant:
                subj, pred, obj = relevant[0]
                return VQAAnswer(
                    answer=f"{subj} is {pred} {obj}",
                    confidence=0.7,
                    reasoning_type="symbolic",
                    explanation=explanation,
                )

        return VQAAnswer(
            answer="Unable to determine",
            confidence=0.0,
            reasoning_type="symbolic",
            explanation=["No matching reasoning pattern"],
        )

    def _extract_target(self, question: str) -> str:
        """Extract target object from question."""
        stop_words = {"how", "many", "is", "there", "are", "do", "you", "see", "can",
                      "a", "an", "the", "in", "on", "at", "of", "this", "that", "image", "photo", "picture"}
        words = question.replace("?", "").split()
        targets = [w for w in words if w.lower() not in stop_words]
        return targets[-1] if targets else ""
