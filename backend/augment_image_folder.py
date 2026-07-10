from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

try:
    from backend.augment_tv_dataset import augment_image
except ImportError:
    from augment_tv_dataset import augment_image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_files(folder: Path) -> list[Path]:
    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and "_aug_" not in path.stem
    ]


def augment_folder(folder: Path, variants: int, seed: int) -> None:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")

    rng = random.Random(seed)
    originals = image_files(folder)
    created = 0

    for image_path in originals:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            for index in range(variants):
                output_path = folder / f"{image_path.stem}_aug_{index + 1}.jpg"
                if output_path.exists():
                    continue
                augmented = augment_image(image, rng)
                augmented.save(output_path, format="JPEG", quality=90)
                created += 1

    total_images = sum(
        1
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"Original images: {len(originals)}")
    print(f"Augmented images created: {created}")
    print(f"Total images now: {total_images}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment all images in one folder.")
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    augment_folder(args.folder, args.variants, args.seed)


if __name__ == "__main__":
    main()
