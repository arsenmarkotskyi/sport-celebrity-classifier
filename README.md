# Sport celebrity classifier

Image classification for **sport celebrities**: **PyTorch / ResNet18**, **Kaggle** dataset, **FastAPI** web UI (upload form + results page).

**Google Colab (notebook on Drive):** [Open in Colab](https://colab.research.google.com/drive/1RYuGSo96n565ktxwE_sVrTf_RFDdUi6T#scrollTo=Bwv0_YMshJIM)

Same flow from the repo (after `git push`): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arsenmarkotskyi/sport-celebrity-classifier/blob/main/notebooks/sport_celebrity_colab.ipynb)

GitHub repository: [github.com/arsenmarkotskyi/sport-celebrity-classifier](https://github.com/arsenmarkotskyi/sport-celebrity-classifier) (must exist on GitHub after your first `git push`).

## Dataset

- **Kaggle:** [Sport Celebrity Image Classification](https://www.kaggle.com/datasets/yaswanthgali/sport-celebrity-image-classification) (author: yaswanthgali).
- Download in code uses `kagglehub` (Kaggle credentials: `KAGGLE_API_TOKEN` or legacy `~/.kaggle/kaggle.json` / env vars — see notebook).

## Repository layout

| Path | Description |
|------|-------------|
| `sport_celebrity/train.py` | Training (train/val split, saves `artifacts/model.pt`) |
| `sport_celebrity/predict.py` | CLI inference for a single image |
| `sport_celebrity/inference.py` | Shared model load + top-k predictions |
| `sport_celebrity/server.py` | FastAPI app |
| `sport_celebrity/templates/` | HTML templates (upload / result) |
| `notebooks/sport_celebrity_colab.ipynb` | Google Colab: Kaggle → clone → train → download `artifacts.zip` |

## Requirements

- Python **3.10+**
- **Kaggle** credentials to download the dataset (locally or Colab Secrets — see notebook).

## Local setup

```bash
git clone https://github.com/arsenmarkotskyi/sport-celebrity-classifier.git
cd sport-celebrity-classifier
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[web]"
```

Training / CLI only (no web extras):

```bash
pip install -e .
```

## Train the model

```bash
python -m sport_celebrity.train
```

Useful flags (see `python -m sport_celebrity.train --help`):

- `--data-dir PATH` — custom ImageFolder root (otherwise downloads via Kaggle).
- `--epochs`, `--batch-size`, `--out-dir` (default `artifacts/`).
- `--no-pretrained` — skip ImageNet weight download (if SSL issues; otherwise `certifi` is a dependency and is wired in `train.py`).

After training you get `artifacts/model.pt` and `artifacts/class_names.json`.

## Web UI (FastAPI)

```bash
source .venv/bin/activate
python -m sport_celebrity.server
```

Open in the browser: **http://127.0.0.1:8000**

Custom port or checkpoint:

```bash
PORT=8080 SPORT_CELEBRITY_CHECKPOINT=/path/to/model.pt python -m sport_celebrity.server
```

## Google Colab

1. Open the **[Drive notebook](https://colab.research.google.com/drive/1RYuGSo96n565ktxwE_sVrTf_RFDdUi6T#scrollTo=Bwv0_YMshJIM)** — primary link for submission. In Colab set **Share → General access** to **“Anyone with the link”** (or add your mentor).
2. Alternatively use the **Open in Colab** badge from GitHub (works after `git push` to `arsenmarkotskyi/sport-celebrity-classifier`).
3. Enable **Runtime → Change runtime type → GPU** (recommended).
4. **Kaggle in Colab:** usually one secret **`KAGGLE_API_TOKEN`** (token `KGAT_...` from [kaggle.com/settings](https://www.kaggle.com/settings) → API) + **Notebook access**. Legacy: **`KAGGLE_USERNAME`** / **`KAGGLE_KEY`** or `kaggle.json` (see notebook).
5. Run cells top to bottom (clone cell targets `arsenmarkotskyi`).
6. After training, download **`artifacts.zip`** and unzip at the root of your local clone so `artifacts/model.pt` matches the server default.

Copy in repo: [`notebooks/sport_celebrity_colab.ipynb`](notebooks/sport_celebrity_colab.ipynb).

## CLI prediction

```bash
python -m sport_celebrity.predict --image path/to/photo.jpg --checkpoint artifacts/model.pt
```

## Screenshots

Add images to the repo (e.g. `screenshots/`) and embed markdown here, for example:

```markdown
![Upload form](screenshots/upload.png)
![Prediction result](screenshots/result.png)
```

## Before submitting to your mentor

- **GitHub repo link** (public or mentor has access).
- **Colab link** (above) — **Share → General access** so the mentor can open it.
- **Dataset** link (in “Dataset” section).
- **README** with run instructions (`train`, web server) — this file.
- Optional per brief: **two UI screenshots** (section above).

If all of the above is done and the project runs locally / in Colab, **you can send it to the mentor**; ask them if a separate report or EDA notebook is required (not included as a standalone artifact here).

## License and data

- Project code: per repository owner terms.
- Kaggle images belong to their rights holders; use only within Kaggle terms and your course rules.
