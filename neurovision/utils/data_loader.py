"""Dataset loading utilities for neurosymbolic vision tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
from PIL import Image


class DataLoader:
    """Flexible data loader for image datasets.

    Supports:
    - Directory-based datasets (images in folders by class)
    - Image list files
    - Custom transforms
    """

    def __init__(
        self,
        root: str | Path,
        transform: Optional[Callable] = None,
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff"),
        recursive: bool = True,
    ):
        self.root = Path(root)
        self.transform = transform
        self.extensions = extensions
        self.recursive = recursive
        self._files: list[Path] = []
        self._labels: list[str] = []
        self._scan()

    def _scan(self) -> None:
        """Scan the root directory for images."""
        if not self.root.exists():
            return
        pattern = "**/*" if self.recursive else "*"
        for path in sorted(self.root.glob(pattern)):
            if path.suffix.lower() in self.extensions:
                self._files.append(path)
                # Use parent directory name as label
                self._labels.append(path.parent.name)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, idx: int) -> tuple[Image.Image, str]:
        """Get image and label by index.

        Args:
            idx: Dataset index.

        Returns:
            Tuple of (image, label).
        """
        image = Image.open(self._files[idx]).convert("RGB")
        label = self._labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

    def __iter__(self) -> Iterator[tuple[Image.Image, str]]:
        for i in range(len(self)):
            yield self[i]

    @property
    def files(self) -> list[Path]:
        return self._files

    @property
    def labels(self) -> list[str]:
        return self._labels

    @property
    def classes(self) -> list[str]:
        return sorted(set(self._labels))

    def get_by_class(self, class_name: str) -> list[tuple[Image.Image, str]]:
        """Get all images for a specific class."""
        return [self[i] for i, label in enumerate(self._labels) if label == class_name]

    def split(
        self, train_ratio: float = 0.8, seed: int = 42
    ) -> tuple[list[int], list[int]]:
        """Split dataset indices into train/val.

        Args:
            train_ratio: Fraction for training.
            seed: Random seed.

        Returns:
            Tuple of (train_indices, val_indices).
        """
        rng = np.random.RandomState(seed)
        indices = list(range(len(self)))
        rng.shuffle(indices)
        split_point = int(len(indices) * train_ratio)
        return indices[:split_point], indices[split_point:]

    def batch_iter(
        self, batch_size: int = 32, shuffle: bool = True, seed: int = 42
    ) -> Iterator[list[tuple[Image.Image, str]]]:
        """Iterate over the dataset in batches.

        Args:
            batch_size: Images per batch.
            shuffle: Shuffle order.
            seed: Random seed for shuffling.

        Yields:
            Batches of (image, label) tuples.
        """
        indices = list(range(len(self)))
        if shuffle:
            rng = np.random.RandomState(seed)
            rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            yield [self[i] for i in batch_idx]

    @classmethod
    def from_file_list(
        cls,
        file_list: str | Path,
        root: str | Path = "",
        transform: Optional[Callable] = None,
    ) -> DataLoader:
        """Create a DataLoader from a file list.

        Args:
            file_list: Path to text file with image paths (one per line).
            root: Optional root directory prefix.
            transform: Optional image transform.

        Returns:
            DataLoader instance.
        """
        loader = cls.__new__(cls)
        loader.root = Path(root)
        loader.transform = transform
        loader.extensions = ()
        loader.recursive = False
        loader._files = []
        loader._labels = []

        for line in Path(file_list).read_text().strip().split("\n"):
            parts = line.strip().split()
            path = Path(root) / parts[0] if root else Path(parts[0])
            label = parts[1] if len(parts) > 1 else path.parent.name
            loader._files.append(path)
            loader._labels.append(label)

        return loader
