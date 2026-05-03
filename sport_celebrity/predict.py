"""Run inference on a single image using a saved checkpoint."""

from __future__ import annotations

import argparse

from PIL import Image

from sport_celebrity.inference import load_classifier, predict_topk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default="artifacts/model.pt")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--top-k", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, device, tfm, class_names = load_classifier(args.checkpoint)
    with Image.open(args.image) as im:
        rows = predict_topk(model, device, tfm, class_names, im, k=args.top_k)
    print("Top predictions:")
    for name, p in rows:
        print(f"  {name}: {p:.3f}")


if __name__ == "__main__":
    main()
