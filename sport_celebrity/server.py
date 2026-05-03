"""FastAPI web UI: upload an image, show classifier predictions."""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from sport_celebrity.inference import predict_topk

_PACKAGE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(_PACKAGE_DIR / "templates"))

DEFAULT_CHECKPOINT = Path("artifacts/model.pt")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sport_celebrity.inference import load_classifier

    raw = os.environ.get("SPORT_CELEBRITY_CHECKPOINT", str(DEFAULT_CHECKPOINT))
    path = Path(raw).expanduser()
    if not path.is_file():
        app.state.classifier_error = (
            f"Checkpoint not found: {path.resolve()}. Train first: python -m sport_celebrity.train"
        )
        app.state.classifier = None
    else:
        app.state.classifier_error = None
        app.state.classifier = load_classifier(path)
    yield


app = FastAPI(title="Sport celebrity classifier", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    err = getattr(request.app.state, "classifier_error", None)
    return templates.TemplateResponse(
        request,
        "index.html",
        {"title": "Upload", "load_error": err},
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> HTMLResponse:
    bundle = getattr(request.app.state, "classifier", None)
    load_err = getattr(request.app.state, "classifier_error", None)
    if bundle is None:
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "title": "Result",
                "error": load_err or "Model is not loaded.",
                "rows": [],
                "filename": file.filename or "",
            },
            status_code=503,
        )

    model, device, tfm, class_names = bundle
    data = await file.read()
    if not data:
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "title": "Result",
                "error": "Empty file.",
                "rows": [],
                "filename": file.filename or "",
            },
            status_code=400,
        )

    try:
        with Image.open(io.BytesIO(data)) as opened:
            pil_image = opened.copy()
        rows = predict_topk(model, device, tfm, class_names, pil_image, k=5)
    except UnidentifiedImageError:
        return templates.TemplateResponse(
            request,
            "result.html",
            {
                "title": "Result",
                "error": "Could not read the image. Use JPG, PNG, or WebP.",
                "rows": [],
                "filename": file.filename or "",
            },
            status_code=400,
        )

    return templates.TemplateResponse(
        request,
        "result.html",
        {
            "title": "Result",
            "error": None,
            "rows": rows,
            "filename": file.filename or "",
        },
    )


def main() -> None:
    import uvicorn

    uvicorn.run(
        "sport_celebrity.server:app",
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8000")),
        reload=True,
    )


if __name__ == "__main__":
    main()
