"""Shared PyTorch inference for CLI and the FastAPI app."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def build_eval_transform(image_size: int) -> transforms.Compose:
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


def load_classifier(
    checkpoint_path: Path | str,
    *,
    device: torch.device | None = None,
) -> tuple[nn.Module, torch.device, transforms.Compose, list[str]]:
    """Load ResNet18 head + weights from a checkpoint written by ``train.py``."""
    path = Path(checkpoint_path).expanduser().resolve()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    class_names: list[str] = list(ckpt["class_names"])
    image_size = int(ckpt.get("image_size", 224))

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    tfm = build_eval_transform(image_size)
    return model, device, tfm, class_names


def predict_topk(
    model: nn.Module,
    device: torch.device,
    tfm: transforms.Compose,
    class_names: list[str],
    image: Image.Image,
    *,
    k: int = 5,
) -> list[tuple[str, float]]:
    """Return up to ``k`` (label, probability) pairs, sorted by probability descending."""
    k = max(1, min(k, len(class_names)))
    tensor = tfm(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    values, indices = torch.topk(probs, k)
    return [(class_names[int(i)], float(p)) for i, p in zip(indices, values)]
