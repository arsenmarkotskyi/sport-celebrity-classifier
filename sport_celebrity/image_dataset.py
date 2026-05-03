"""PyTorch Dataset from explicit image paths and labels."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_transforms(
    image_size: int = 224,
    *,
    is_training: bool,
) -> transforms.Compose:
    if is_training:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class PathsDataset(Dataset):
    """Image classification from (path, label) pairs."""

    def __init__(
        self,
        paths: list[Path],
        labels: list[int],
        transform: transforms.Compose,
    ) -> None:
        if len(paths) != len(labels):
            raise ValueError("paths and labels must have the same length.")
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        label = self.labels[idx]
        with Image.open(path) as im:
            image = im.convert("RGB")
        return self.transform(image), label
