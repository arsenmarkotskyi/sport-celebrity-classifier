# Sport celebrity classifier

Класифікація зображень спортивних селебріті: **PyTorch / ResNet18**, датасет з **Kaggle**, веб-інтерфейс на **FastAPI** (форма завантаження + сторінка результатів).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/sport-celebrity-classifier/blob/main/notebooks/sport_celebrity_colab.ipynb)

> Заміни `YOUR_GITHUB_USERNAME` у посиланні вище та в ноутбуці після публікації репозиторію на GitHub.

## Датасет

- **Kaggle:** [Sport Celebrity Image Classification](https://www.kaggle.com/datasets/yaswanthgali/sport-celebrity-image-classification) (автор: yaswanthgali).
- Завантаження в коді: `kagglehub` (потрібні облікові дані Kaggle: `~/.kaggle/kaggle.json` або змінні середовища).

## Структура репозиторію

| Шлях | Опис |
|------|------|
| `sport_celebrity/train.py` | Навчання (train/val split, збереження `artifacts/model.pt`) |
| `sport_celebrity/predict.py` | CLI-інференс для одного зображення |
| `sport_celebrity/inference.py` | Спільна логіка завантаження моделі та топ-k передбачень |
| `sport_celebrity/server.py` | FastAPI-додаток |
| `sport_celebrity/templates/` | HTML-шаблони (upload / result) |
| `notebooks/sport_celebrity_colab.ipynb` | Google Colab: Kaggle → clone repo → train → завантаження `artifacts.zip` |

## Вимоги

- Python **3.10+**
- Облікові дані **Kaggle** для завантаження датасету (локально або через Colab Secrets — див. ноутбук).

## Локальне встановлення

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/sport-celebrity-classifier.git
cd sport-celebrity-classifier
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[web]"
```

Без веб-залежностей (лише тренування / CLI):

```bash
pip install -e .
```

## Навчання моделі

```bash
python -m sport_celebrity.train
```

Корисні параметри (див. `python -m sport_celebrity.train --help`):

- `--data-dir ШЛЯХ` — свій корінь ImageFolder (інакше тягне датасет через Kaggle).
- `--epochs`, `--batch-size`, `--out-dir` (за замовчуванням `artifacts/`).
- `--no-pretrained` — без завантаження ImageNet-ваг (якщо проблеми з SSL; інакше `certifi` уже в залежностях і налаштовується в `train.py`).

Після тренування з’являться `artifacts/model.pt` та `artifacts/class_names.json`.

## Веб-інтерфейс (FastAPI)

```bash
source .venv/bin/activate
python -m sport_celebrity.server
```

Відкрий у браузері: **http://127.0.0.1:8000**

Інший порт або чекпоінт:

```bash
PORT=8080 SPORT_CELEBRITY_CHECKPOINT=/шлях/до/model.pt python -m sport_celebrity.server
```

## Google Colab

1. Відкрий ноутбук за бейджем **Open in Colab** (після заміни `YOUR_GITHUB_USERNAME` у посиланні).
2. Увімкни **Runtime → Change runtime type → GPU** (рекомендовано).
3. Додай **Secrets** `KAGGLE_USERNAME` та `KAGGLE_KEY` (з `kaggle.json`) або завантаж `kaggle.json` вручну (інструкції в ноутбуці).
4. У клітинці клонування вкажи свій `GITHUB_USER` і виконай клітинки по порядку.
5. Після тренування завантаж **`artifacts.zip`** і розпакуй у корінь локального клону, щоб `artifacts/model.pt` збігався з очікуванням сервера.

Ноутбук: [`notebooks/sport_celebrity_colab.ipynb`](notebooks/sport_celebrity_colab.ipynb).

## CLI-передбачення

```bash
python -m sport_celebrity.predict --image path/to/photo.jpg --checkpoint artifacts/model.pt
```

## Скріншоти інтерфейсу

Додай у репозиторій зображення (наприклад у папку `screenshots/`) і встав сюди markdown, наприклад:

```markdown
![Форма завантаження](screenshots/upload.png)
![Результат класифікації](screenshots/result.png)
```

## Ліцензія та дані

- Код проєкту — за умовами репозиторію власника.
- Зображення в датасеті Kaggle належать відповідним правовласникам; використовуй лише в межах умов Kaggle та навчального завдання.
