"""Generate original synthetic images used by the examples."""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent


def main() -> None:
    geometric = Image.new("RGB", (400, 400), (238, 238, 232))
    draw = ImageDraw.Draw(geometric)
    draw.ellipse((35, 35, 145, 145), fill=(220, 35, 35))
    draw.rectangle((265, 265, 365, 365), fill=(35, 90, 210))
    geometric.save(HERE / "geometric_scene.png")

    objects = Image.new("RGB", (400, 400), (240, 238, 228))
    draw = ImageDraw.Draw(objects)
    draw.polygon(((200, 35), (260, 145), (140, 145)), fill=(245, 195, 25))
    draw.rectangle((115, 270, 285, 355), fill=(45, 145, 65))
    objects.save(HERE / "object_scene.png")
    print("Created geometric_scene.png and object_scene.png")


if __name__ == "__main__":
    main()
