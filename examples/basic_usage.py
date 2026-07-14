"""Run a deterministic occlusion analysis without a model or API key."""

from pathlib import Path

from PIL import Image

from vlm_occlusion import analyze_occlusion

HERE = Path(__file__).parent
PROJECT_ROOT = HERE.parent
IMAGE_PATH = PROJECT_ROOT / "docs" / "images" / "robotics_workbench_input.png"


def describe_image(image: Image.Image) -> int:
    """Return red-pixel evidence for the lamp claim (a mock VLM response)."""
    return sum(
        1 for red, green, blue in image.convert("RGB").getdata()
        if red > 170 and red > green * 1.7 and red > blue * 1.7
    )


def claim_score(visible_red_pixels: int) -> float:
    """Use visible red area as deterministic evidence for the target claim."""
    return float(visible_red_pixels)


def main() -> None:
    output_dir = PROJECT_ROOT / "docs" / "images"
    output = output_dir / "robotics_workbench_heatmap.png"
    result = analyze_occlusion(
        IMAGE_PATH, describe_image, claim_score, grid_size=(4, 4),
        occlusion="black", output_path=output,
    )
    assert result["most_influential_region"]["row"] == 1
    assert result["most_influential_region"]["column"] == 0

    # Save the strongest perturbation shown in the README.
    source = Image.open(IMAGE_PATH).convert("RGB")
    box = tuple(result["most_influential_region"]["box"])
    occluded = source.copy()
    occluded.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "black"), box)
    occluded_path = output_dir / "robotics_workbench_occluded.png"
    occluded.save(occluded_path)

    print("Most influential region:", result["most_influential_region"])
    print("Occluded image:", occluded_path)
    print("Visualization:", result["visualization_path"])


if __name__ == "__main__":
    main()
