"""Locate Kaggle image folders and build stratified train/val file lists."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def list_images_in_dir(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and is_image_file(p))


def looks_like_imagefolder_root(folder: Path) -> bool:
    """True if direct subfolders look like class folders with at least one image each."""
    if not folder.is_dir():
        return False
    subdirs = [p for p in folder.iterdir() if p.is_dir()]
    if len(subdirs) < 2:
        return False
    for d in subdirs:
        if not list_images_in_dir(d):
            return False
    return True


def discover_imagefolder_root(downloaded_path: Path) -> Path:
    """
    Find a directory suitable for torchvision-style class folders.

    Handles common Kaggle layouts: nested single folder, optional ``train/`` subdir.
    """
    downloaded_path = downloaded_path.resolve()
    if not downloaded_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {downloaded_path}")

    candidates: list[Path] = []
    train_dir = downloaded_path / "train"
    if looks_like_imagefolder_root(train_dir):
        return train_dir

    if looks_like_imagefolder_root(downloaded_path):
        return downloaded_path

    for child in downloaded_path.rglob("*"):
        if child.is_dir() and looks_like_imagefolder_root(child):
            candidates.append(child)

    if not candidates:
        raise RuntimeError(
            "Could not find class folders with images under "
            f"{downloaded_path}. Open the folder and adjust discover_imagefolder_root."
        )

    # Prefer shallowest path (usually the canonical train root).
    candidates.sort(key=lambda p: (len(p.parts), str(p)))
    return candidates[0]


def collect_labeled_paths(image_root: Path) -> tuple[list[Path], list[int], list[str]]:
    """
    Build parallel lists of image paths, integer labels, and class names (sorted).

    Returns
    -------
    paths, labels, class_names
    """
    image_root = image_root.resolve()
    class_dirs = sorted(p for p in image_root.iterdir() if p.is_dir())
    class_names = [d.name for d in class_dirs]
    name_to_idx = {name: i for i, name in enumerate(class_names)}

    paths: list[Path] = []
    labels: list[int] = []
    for d in class_dirs:
        label = name_to_idx[d.name]
        for img in list_images_in_dir(d):
            paths.append(img)
            labels.append(label)

    if len(paths) < 4:
        raise RuntimeError(f"Too few images found under {image_root}.")

    return paths, labels, class_names


def train_val_split_stratified(
    paths: Iterable[Path],
    labels: Iterable[int],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[int], list[Path], list[int]]:
    """Stratified split: by default 80% train, 20% validation."""
    from sklearn.model_selection import train_test_split

    p = list(paths)
    y = list(labels)
    kwargs = dict(test_size=val_fraction, random_state=seed, shuffle=True)
    # Stratify only when every class has at least two samples (sklearn requirement).
    from collections import Counter

    counts = Counter(y)
    if all(counts[i] >= 2 for i in counts):
        kwargs["stratify"] = y
    train_p, val_p, train_y, val_y = train_test_split(p, y, **kwargs)
    return train_p, train_y, val_p, val_y
