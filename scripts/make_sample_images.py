import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def make_scene(seed: int, size: int = 256) -> Image.Image:
    rng = random.Random(seed)
    image = Image.new(
        "RGB",
        (size, size),
        (rng.randrange(40, 220), rng.randrange(40, 220), rng.randrange(40, 220)),
    )
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(size), rng.randrange(size)
        radius = rng.randrange(max(4, size // 30), max(8, size // 5))
        color = tuple(rng.randrange(20, 240) for _ in range(3))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return image


def save_jpeg(image: Image.Image, path: Path, quality: int = 88) -> None:
    image.convert("RGB").save(path, format="JPEG", quality=quality, optimize=True)


def generate(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    for seed in range(4):
        base = make_scene(seed)
        save_jpeg(base, output_dir / f"sample_{index:02d}.jpg")
        index += 1

        resized = base.resize((192, 192)).resize((256, 256))
        save_jpeg(resized, output_dir / f"sample_{index:02d}.jpg", quality=68)
        index += 1

        cropped = base.crop((12, 8, 244, 240)).resize((256, 256))
        save_jpeg(cropped, output_dir / f"sample_{index:02d}.jpg", quality=78)
        index += 1

    for seed in range(20, 28):
        save_jpeg(make_scene(seed), output_dir / f"sample_{index:02d}.jpg")
        index += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ClusterFlow sample JPEG images")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sample_images"),
        help="Directory to receive 20 generated JPEGs",
    )
    args = parser.parse_args()
    generate(args.output_dir)
    print(f"Generated 20 JPEG images in {args.output_dir}")


if __name__ == "__main__":
    main()
