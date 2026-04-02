"""Vision backbone encoders for feature extraction."""

from __future__ import annotations

from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
from PIL import Image


class BackboneType(str, Enum):
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"
    VIT_B16 = "vit_b_16"
    VIT_L16 = "vit_l_16"
    CLIP_VIT = "clip_vit"


class VisionBackbone(nn.Module):
    """Unified vision backbone for feature extraction.

    Supports ResNet, ViT, and CLIP-based encoders with a consistent
    interface for downstream tasks.
    """

    def __init__(
        self,
        backbone_type: str | BackboneType = BackboneType.CLIP_VIT,
        pretrained: bool = True,
        frozen: bool = False,
        output_dim: Optional[int] = None,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.backbone_type = BackboneType(backbone_type)
        self.pretrained = pretrained
        self.frozen = frozen
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._feature_dim: int = 0
        self.encoder: Optional[nn.Module] = None
        self.projection: Optional[nn.Module] = None
        self._preprocess = None
        self._build_backbone()

        if output_dim and output_dim != self._feature_dim:
            self.projection = nn.Linear(self._feature_dim, output_dim)
        if frozen:
            self._freeze()

    def _build_backbone(self) -> None:
        """Build the backbone encoder."""
        if self.backbone_type == BackboneType.CLIP_VIT:
            self._build_clip()
        elif self.backbone_type in (BackboneType.RESNET50, BackboneType.RESNET101):
            self._build_resnet()
        elif self.backbone_type in (BackboneType.VIT_B16, BackboneType.VIT_L16):
            self._build_vit()

    def _build_clip(self) -> None:
        """Build CLIP vision encoder."""
        from neurovision.models.clip_wrapper import CLIPWrapper

        clip = CLIPWrapper(model_name="ViT-L/14", device=self.device)
        self.encoder = clip
        self._feature_dim = clip.embedding_dim

    def _build_resnet(self) -> None:
        """Build ResNet encoder (feature extractor without final FC)."""
        import torchvision.models as models

        weights = "DEFAULT" if self.pretrained else None
        if self.backbone_type == BackboneType.RESNET50:
            resnet = models.resnet50(weights=weights)
            self._feature_dim = 2048
        else:
            resnet = models.resnet101(weights=weights)
            self._feature_dim = 2048
        # Remove the final classification layer
        self.encoder = nn.Sequential(*list(resnet.children())[:-1], nn.Flatten())

    def _build_vit(self) -> None:
        """Build Vision Transformer encoder."""
        import torchvision.models as models

        weights = "DEFAULT" if self.pretrained else None
        if self.backbone_type == BackboneType.VIT_B16:
            vit = models.vit_b_16(weights=weights)
            self._feature_dim = 768
        else:
            vit = models.vit_l_16(weights=weights)
            self._feature_dim = 1024
        # Use the encoder trunk without classification head
        self.encoder = nn.Sequential(
            vit.conv_proj,
            nn.Flatten(2),
        )
        self._vit_model = vit
        self._feature_dim = vit.hidden_dim

    def _freeze(self) -> None:
        """Freeze backbone parameters."""
        if self.encoder is not None:
            for param in self.encoder.parameters():
                param.requires_grad = False

    @property
    def feature_dim(self) -> int:
        """Return the output feature dimension."""
        if self.projection is not None:
            return self.projection.out_features
        return self._feature_dim

    def extract_features(self, images: list[Image.Image] | torch.Tensor) -> torch.Tensor:
        """Extract feature vectors from images.

        Args:
            images: PIL images or preprocessed tensor batch.

        Returns:
            Feature tensor of shape (N, D).
        """
        if self.backbone_type == BackboneType.CLIP_VIT:
            features = self.encoder.encode_image(images)
        elif isinstance(images, list):
            from torchvision import transforms

            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            tensor = torch.stack([transform(img) for img in images]).to(self.device)
            features = self.encoder(tensor)
        else:
            features = self.encoder(images.to(self.device))

        if self.projection is not None:
            features = self.projection(features)
        return features

    def forward(self, x: torch.Tensor | list[Image.Image]) -> torch.Tensor:
        """Forward pass through the backbone.

        Args:
            x: Input images as tensor or PIL list.

        Returns:
            Feature tensor.
        """
        return self.extract_features(x)
