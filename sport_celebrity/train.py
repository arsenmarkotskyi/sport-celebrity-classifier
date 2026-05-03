"""Train a sport-celebrity classifier with an 80/20 train/validation split."""

from __future__ import annotations

import argparse
import json
import os
import ssl
from pathlib import Path
from urllib.error import URLError

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from sport_celebrity.dataset_utils import (
    collect_labeled_paths,
    discover_imagefolder_root,
    train_val_split_stratified,
)
from sport_celebrity.download import download_dataset
from sport_celebrity.image_dataset import PathsDataset, build_transforms


def configure_https_ca_bundle() -> None:
    """Point default HTTPS context at certifi's CA bundle (fixes many macOS SSL verify failures)."""
    try:
        import certifi
    except ImportError:
        return
    bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", bundle)
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=bundle)  # type: ignore[method-assign]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Local dataset root (skips kagglehub if set).",
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val-fraction", type=float, default=0.2, help="Validation share (e.g. 0.2 => 80/20).")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-dir",
        type=str,
        default="artifacts",
        help="Directory for model.pt and class_names.json",
    )
    p.add_argument(
        "--torch-home",
        type=str,
        default=None,
        help="Sets TORCH_HOME so ImageNet weights download/cache in this folder.",
    )
    p.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch (no ImageNet weights download).",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int, device: torch.device, *, use_pretrained: bool) -> nn.Module:
    from torchvision import models

    if use_pretrained:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    else:
        model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(device)


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, float]:
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    configure_https_ca_bundle()
    set_seed(args.seed)

    if args.torch_home:
        os.environ["TORCH_HOME"] = str(Path(args.torch_home).expanduser().resolve())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if args.data_dir:
        raw_root = Path(args.data_dir).expanduser().resolve()
    else:
        raw_root = Path(download_dataset()).resolve()

    image_root = discover_imagefolder_root(raw_root)
    print("Using class folders under:", image_root)

    paths, labels, class_names = collect_labeled_paths(image_root)
    train_p, train_y, val_p, val_y = train_val_split_stratified(
        paths, labels, val_fraction=args.val_fraction, seed=args.seed
    )
    print(
        f"Split {args.val_fraction:.0%} validation: "
        f"train={len(train_p)}, val={len(val_p)}, classes={len(class_names)}"
    )

    train_ds = PathsDataset(
        train_p,
        train_y,
        build_transforms(args.image_size, is_training=True),
    )
    val_ds = PathsDataset(
        val_p,
        val_y,
        build_transforms(args.image_size, is_training=False),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    try:
        model = build_model(len(class_names), device, use_pretrained=not args.no_pretrained)
    except URLError as e:
        if args.no_pretrained:
            raise
        raise RuntimeError(
            "Could not download ImageNet weights (HTTPS/SSL). Try: "
            "(1) pip install -U certifi then re-run; "
            "(2) run macOS 'Install Certificates.command' for this Python; "
            "(3) python -m sport_celebrity.train --no-pretrained"
        ) from e
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            ckpt = {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "val_acc": val_acc,
            }
            torch.save(ckpt, out_dir / "model.pt")
            with (out_dir / "class_names.json").open("w", encoding="utf-8") as f:
                json.dump(class_names, f, ensure_ascii=False, indent=2)

    print("Best val accuracy:", best_val_acc)
    print("Saved:", out_dir / "model.pt")


if __name__ == "__main__":
    main()
