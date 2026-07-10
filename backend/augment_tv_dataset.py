from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "TV_datasets_cleaned_dedup"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "TV_datasets_augmented"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def image_files(folder: Path) -> list[Path]:
    return [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def augment_image(image: Image.Image, rng: random.Random) -> Image.Image:
    output = image.copy()

    if rng.random() < 0.65:
        output = ImageOps.mirror(output)

    angle = rng.uniform(-8, 8)
    output = output.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))

    width, height = output.size
    crop_ratio = rng.uniform(0.88, 1.0)
    crop_width = int(width * crop_ratio)
    crop_height = int(height * crop_ratio)
    left = rng.randint(0, width - crop_width)
    top = rng.randint(0, height - crop_height)
    output = output.crop((left, top, left + crop_width, top + crop_height)).resize(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    output = ImageEnhance.Brightness(output).enhance(rng.uniform(0.85, 1.15))
    output = ImageEnhance.Contrast(output).enhance(rng.uniform(0.85, 1.2))
    output = ImageEnhance.Color(output).enhance(rng.uniform(0.85, 1.15))
    return output


def copy_validation_split(source_dir: Path, target_dir: Path) -> int:
    copied = 0
    source_val = source_dir / "val"
    target_val = target_dir / "val"
    for label_dir in sorted(source_val.iterdir()):
        if not label_dir.is_dir():
            continue
        output_label_dir = target_val / label_dir.name
        output_label_dir.mkdir(parents=True, exist_ok=True)
        for source_image in image_files(label_dir):
            shutil.copy2(source_image, output_label_dir / source_image.name)
            copied += 1
    return copied


def augment_training_split(source_dir: Path, target_dir: Path, variants: int, seed: int) -> int:
    rng = random.Random(seed)
    created = 0
    source_train = source_dir / "train"
    target_train = target_dir / "train"

    for label_dir in sorted(source_train.iterdir()):
        if not label_dir.is_dir():
            continue

        output_label_dir = target_train / label_dir.name
        output_label_dir.mkdir(parents=True, exist_ok=True)

        for source_image in image_files(label_dir):
            with Image.open(source_image) as image:
                image = image.convert("RGB")
                original_target = output_label_dir / source_image.name
                image.save(original_target, format="JPEG", quality=92)
                created += 1

                for index in range(variants):
                    augmented = augment_image(image, rng)
                    output_path = output_label_dir / f"{source_image.stem}_aug_{index + 1}.jpg"
                    augmented.save(output_path, format="JPEG", quality=90)
                    created += 1

    return created


def augment_dataset(source_dir: Path, target_dir: Path, variants: int, seed: int) -> None:
    if not (source_dir / "train").is_dir() or not (source_dir / "val").is_dir():
        raise FileNotFoundError(f"Expected train/val folders in: {source_dir}")

    if target_dir.exists():
        shutil.rmtree(target_dir)

    train_count = augment_training_split(source_dir, target_dir, variants, seed)
    val_count = copy_validation_split(source_dir, target_dir)

    print(f"Augmented dataset created at: {target_dir}")
    print(f"Training images: {train_count}")
    print(f"Validation images copied unchanged: {val_count}")
    print(f"Variants per training image: {variants}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create augmented training images for the Sony TV CNN dataset.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--variants", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    augment_dataset(args.source_dir, args.target_dir, args.variants, args.seed)


if __name__ == "__main__":
    main()
