"""CLIP model wrapper for vision-language encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


@dataclass
class CLIPOutput:
    """Output from CLIP encoding."""

    image_features: Optional[torch.Tensor] = None
    text_features: Optional[torch.Tensor] = None
    logits_per_image: Optional[torch.Tensor] = None
    logits_per_text: Optional[torch.Tensor] = None
    similarity: Optional[torch.Tensor] = None


class CLIPWrapper(nn.Module):
    """Wrapper around OpenAI CLIP for unified vision-language encoding.

    Provides a clean interface for image/text encoding, similarity computation,
    and zero-shot classification using CLIP.
    """

    SUPPORTED_MODELS = [
        "ViT-B/32",
        "ViT-B/16",
        "ViT-L/14",
        "ViT-L/14@336px",
    ]

    def __init__(
        self,
        model_name: str = "ViT-L/14",
        device: Optional[str] = None,
        jit: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.jit = jit
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        """Lazy-load the CLIP model on first use."""
        if self._model is not None:
            return
        try:
            import clip

            self._model, self._preprocess = clip.load(
                self.model_name, device=self.device, jit=self.jit
            )
            self._tokenizer = clip.tokenize
        except ImportError:
            try:
                import open_clip

                model_map = {
                    "ViT-B/32": ("ViT-B-32", "openai"),
                    "ViT-B/16": ("ViT-B-16", "openai"),
                    "ViT-L/14": ("ViT-L-14", "openai"),
                    "ViT-L/14@336px": ("ViT-L-14-336", "openai"),
                }
                arch, pretrained = model_map.get(
                    self.model_name, ("ViT-L-14", "openai")
                )
                self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                    arch, pretrained=pretrained, device=self.device
                )
                self._tokenizer = open_clip.get_tokenizer(arch)
            except ImportError:
                raise ImportError(
                    "Install CLIP: `pip install git+https://github.com/openai/CLIP.git` "
                    "or `pip install open-clip-torch`"
                )

    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension for this CLIP variant."""
        dims = {
            "ViT-B/32": 512,
            "ViT-B/16": 512,
            "ViT-L/14": 768,
            "ViT-L/14@336px": 768,
        }
        return dims.get(self.model_name, 768)

    def encode_image(self, images: list[Image.Image] | torch.Tensor) -> torch.Tensor:
        """Encode images to feature vectors.

        Args:
            images: PIL images or preprocessed tensor batch.

        Returns:
            Normalized image feature tensor of shape (N, D).
        """
        self._ensure_loaded()
        if isinstance(images, list):
            tensors = torch.stack([self._preprocess(img) for img in images])
        else:
            tensors = images
        tensors = tensors.to(self.device)
        with torch.no_grad():
            features = self._model.encode_image(tensors)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float()

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Encode texts to feature vectors.

        Args:
            texts: List of text strings.

        Returns:
            Normalized text feature tensor of shape (N, D).
        """
        self._ensure_loaded()
        tokens = self._tokenizer(texts).to(self.device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float()

    def compute_similarity(
        self,
        images: list[Image.Image] | torch.Tensor,
        texts: list[str],
        temperature: float = 100.0,
    ) -> CLIPOutput:
        """Compute image-text similarity scores.

        Args:
            images: PIL images or preprocessed tensor.
            texts: List of text strings.
            temperature: Softmax temperature (CLIP default is 100).

        Returns:
            CLIPOutput with features and similarity matrices.
        """
        image_features = self.encode_image(images)
        text_features = self.encode_text(texts)
        similarity = (image_features @ text_features.T) * temperature
        return CLIPOutput(
            image_features=image_features,
            text_features=text_features,
            logits_per_image=similarity,
            logits_per_text=similarity.T,
            similarity=similarity.softmax(dim=-1),
        )

    def zero_shot_classify(
        self,
        images: list[Image.Image],
        class_names: list[str],
        prompt_template: str = "a photo of a {}",
    ) -> tuple[torch.Tensor, list[str]]:
        """Zero-shot image classification.

        Args:
            images: PIL images.
            class_names: Class label strings.
            prompt_template: Template for class text prompts.

        Returns:
            Tuple of (probabilities, predicted_labels).
        """
        texts = [prompt_template.format(c) for c in class_names]
        output = self.compute_similarity(images, texts)
        probs = output.similarity
        indices = probs.argmax(dim=-1).cpu().tolist()
        labels = [class_names[i] for i in indices]
        return probs, labels

    def forward(
        self,
        images: Optional[list[Image.Image] | torch.Tensor] = None,
        texts: Optional[list[str]] = None,
    ) -> CLIPOutput:
        """Forward pass: encode images and/or texts.

        Args:
            images: Optional PIL images or tensor.
            texts: Optional text strings.

        Returns:
            CLIPOutput with available features.
        """
        image_features = self.encode_image(images) if images is not None else None
        text_features = self.encode_text(texts) if texts is not None else None
        similarity = None
        if image_features is not None and text_features is not None:
            similarity = image_features @ text_features.T
        return CLIPOutput(
            image_features=image_features,
            text_features=text_features,
            similarity=similarity,
        )
