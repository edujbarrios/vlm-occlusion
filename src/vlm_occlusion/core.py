"""Core grid-based occlusion analysis."""

from __future__ import annotations

import math
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

Prediction = str | int | float


def analyze_occlusion(
    image: str | PathLike[str] | Image.Image,
    predict_fn: Callable[[Image.Image], Prediction],
    score_fn: Callable[[Prediction], Real],
    grid_size: tuple[int, int] = (4, 4),
    occlusion: str = "blur",
    output_path: str | PathLike[str] | None = None,
) -> dict[str, Any]:
    """Measure claim sensitivity by occluding each cell of an image grid."""
    source = _load_image(image)
    rows, columns = _validate_grid(grid_size, source.size)
    if occlusion not in {"black", "white", "mean", "blur"}:
        raise ValueError("occlusion must be one of: black, white, mean, blur")
    if not callable(predict_fn):
        raise TypeError("predict_fn must be callable")
    if not callable(score_fn):
        raise TypeError("score_fn must be callable")

    original_prediction = _predict(predict_fn, source.copy())
    original_score = _score(score_fn, original_prediction)
    regions: list[dict[str, Any]] = []

    for row in range(rows):
        for column in range(columns):
            box = _cell_box(source.size, rows, columns, row, column)
            changed = _occlude(source, box, occlusion)
            prediction = _predict(predict_fn, changed)
            score = _score(score_fn, prediction)
            regions.append(
                {
                    "row": row,
                    "column": column,
                    "box": list(box),
                    "prediction": prediction,
                    "score": score,
                    "score_drop": original_score - score,
                }
            )

    largest_drop = max((max(0.0, region["score_drop"]) for region in regions), default=0.0)
    for region in regions:
        positive_drop = max(0.0, region["score_drop"])
        region["importance"] = positive_drop / largest_drop if largest_drop else 0.0

    best = max(regions, key=lambda region: region["importance"])
    most_influential = {
        key: best[key] for key in ("row", "column", "box", "importance")
    }
    importance_scores = [
        [regions[row * columns + column]["importance"] for column in range(columns)]
        for row in range(rows)
    ]

    saved_path: str | None = None
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _visualize(source, regions, best).save(path)
        saved_path = str(path)

    return {
        "original_prediction": original_prediction,
        "original_score": original_score,
        "grid_size": [rows, columns],
        "occlusion": occlusion,
        "most_influential_region": most_influential,
        "regions": regions,
        "importance_scores": importance_scores,
        "visualization_path": saved_path,
    }


def _load_image(image: str | PathLike[str] | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB").copy()
    if isinstance(image, (str, PathLike)):
        try:
            with Image.open(image) as opened:
                return opened.convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError(f"could not load image: {image}") from exc
    raise TypeError("image must be a path or a Pillow Image")


def _validate_grid(grid_size: tuple[int, int], size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(grid_size, (tuple, list))
        or len(grid_size) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in grid_size)
    ):
        raise ValueError("grid_size must contain two integers: (rows, columns)")
    rows, columns = grid_size
    if rows <= 0 or columns <= 0:
        raise ValueError("grid_size values must be greater than zero")
    width, height = size
    if rows > height or columns > width:
        raise ValueError("grid_size cannot create cells smaller than one pixel")
    return rows, columns


def _predict(predict_fn: Callable[[Image.Image], Prediction], image: Image.Image) -> Prediction:
    prediction = predict_fn(image)
    if isinstance(prediction, bool) or not isinstance(prediction, (str, Real)):
        raise TypeError("predict_fn must return text or a real number")
    if isinstance(prediction, Real) and not math.isfinite(float(prediction)):
        raise ValueError("predict_fn returned a non-finite number")
    return prediction


def _score(score_fn: Callable[[Prediction], Real], prediction: Prediction) -> float:
    score = score_fn(prediction)
    if isinstance(score, bool) or not isinstance(score, Real):
        raise TypeError("score_fn must return a real number")
    value = float(score)
    if not math.isfinite(value):
        raise ValueError("score_fn returned a non-finite number")
    return value


def _cell_box(
    size: tuple[int, int], rows: int, columns: int, row: int, column: int
) -> tuple[int, int, int, int]:
    width, height = size
    return (
        column * width // columns,
        row * height // rows,
        (column + 1) * width // columns,
        (row + 1) * height // rows,
    )


def _occlude(image: Image.Image, box: tuple[int, int, int, int], mode: str) -> Image.Image:
    result = image.copy()
    if mode == "black":
        replacement = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "black")
    elif mode == "white":
        replacement = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
    elif mode == "mean":
        mean = tuple(round(value) for value in ImageStat.Stat(image).mean[:3])
        replacement = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), mean)
    else:
        region = image.crop(box)
        radius = max(1.0, min(region.size) / 6)
        replacement = region.filter(ImageFilter.GaussianBlur(radius=radius))
    result.paste(replacement, box)
    return result


def _visualize(
    image: Image.Image, regions: list[dict[str, Any]], best: dict[str, Any]
) -> Image.Image:
    canvas = image.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    for region in regions:
        box = tuple(region["box"])
        importance = region["importance"]
        overlay_draw.rectangle(box, fill=(255, 45, 35, round(importance * 150)))
        label = f"{importance:.2f}"
        overlay_draw.text((box[0] + 3, box[1] + 3), label, fill=(20, 20, 20, 255), font=font)
    canvas = Image.alpha_composite(canvas, overlay)
    draw = ImageDraw.Draw(canvas)
    for region in regions:
        draw.rectangle(tuple(region["box"]), outline=(255, 255, 255, 220), width=1)
    draw.rectangle(tuple(best["box"]), outline=(255, 220, 0, 255), width=3)
    return canvas.convert("RGB")
