from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from vlm_occlusion import analyze_occlusion


def scene() -> Image.Image:
    image = Image.new("RGB", (40, 40), "white")
    ImageDraw.Draw(image).rectangle((0, 0, 19, 19), fill="red")
    return image


def red_score(image: Image.Image) -> float:
    return sum(1 for r, g, b in image.getdata() if r > 200 and g < 50 and b < 50)


def identity(value: float) -> float:
    return value


def test_pillow_image_regions_and_influential_cell() -> None:
    result = analyze_occlusion(scene(), red_score, identity, (2, 2), "white")
    assert len(result["regions"]) == 4
    assert result["most_influential_region"]["row"] == 0
    assert result["most_influential_region"]["column"] == 0
    assert all(0.0 <= score <= 1.0 for row in result["importance_scores"] for score in row)


def test_path_input_and_visualization(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    output = tmp_path / "map.png"
    scene().save(source)
    result = analyze_occlusion(source, red_score, identity, (2, 2), "black", output)
    assert output.is_file()
    assert result["visualization_path"] == str(output)


def test_callbacks_run_for_original_and_each_region() -> None:
    calls = {"predict": 0, "score": 0}
    def predict(image: Image.Image) -> float:
        calls["predict"] += 1
        return red_score(image)
    def score(value: float) -> float:
        calls["score"] += 1
        return value
    analyze_occlusion(scene(), predict, score, (2, 2), "mean")
    assert calls == {"predict": 5, "score": 5}


@pytest.mark.parametrize("grid", [(0, 2), (-1, 2), (2,), (2.0, 2), (41, 2)])
def test_invalid_grid(grid) -> None:
    with pytest.raises(ValueError):
        analyze_occlusion(scene(), red_score, identity, grid)


def test_unsupported_occlusion() -> None:
    with pytest.raises(ValueError, match="occlusion"):
        analyze_occlusion(scene(), red_score, identity, occlusion="noise")


@pytest.mark.parametrize("mode", ["black", "white", "mean", "blur"])
def test_all_occlusion_modes(mode: str) -> None:
    assert len(analyze_occlusion(scene(), red_score, identity, (2, 2), mode)["regions"]) == 4


def test_input_image_is_not_modified() -> None:
    image = scene()
    before = image.tobytes()
    analyze_occlusion(image, red_score, identity, (2, 2), "black")
    assert image.tobytes() == before


def test_invalid_callback_results() -> None:
    with pytest.raises(TypeError, match="predict_fn"):
        analyze_occlusion(scene(), lambda image: {"text": "claim"}, identity)
    with pytest.raises(TypeError, match="score_fn"):
        analyze_occlusion(scene(), red_score, lambda value: "high")


def test_deterministic_result() -> None:
    first = analyze_occlusion(scene(), red_score, identity, (2, 2), "white")
    second = analyze_occlusion(scene(), red_score, identity, (2, 2), "white")
    assert first == second
