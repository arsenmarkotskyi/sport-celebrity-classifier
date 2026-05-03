"""Download the Kaggle dataset via kagglehub."""

from __future__ import annotations

import os

DATASET_SLUG = "yaswanthgali/sport-celebrity-image-classification"


def download_dataset() -> str:
    """
    Download the latest version of the sport celebrity dataset.

    Requires Kaggle credentials (``~/.kaggle/kaggle.json`` or env) if the hub
    needs them for this dataset.
    """
    import kagglehub

    path = kagglehub.dataset_download(DATASET_SLUG)
    return path


def main() -> None:
    path = download_dataset()
    print("Path to dataset files:", path)
    if os.environ.get("SPORT_CELEBRITY_PRINT_ONLY", "").lower() in ("1", "true", "yes"):
        return


if __name__ == "__main__":
    main()
