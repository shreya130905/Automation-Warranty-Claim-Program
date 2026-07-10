from pathlib import Path
from PIL import Image, UnidentifiedImageError
import argparse
import csv
import hashlib
import random

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def validate_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def process_image(source_path: Path, dest_path: Path, size: tuple[int, int]) -> bool:
    try:
        with Image.open(source_path) as img:
            img = img.convert("RGB")
            img = img.resize(size, Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest_path, format="JPEG", quality=90)
        return True
    except (UnidentifiedImageError, OSError) as exc:
        print(f"Skipping corrupted image: {source_path} ({exc})")
        return False


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(records: list[tuple[str, str, int, int]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_path", "label", "width", "height"])
        writer.writerows(records)


def clean_dataset(
    source_dir: Path,
    target_dir: Path,
    output_size: tuple[int, int],
    validation_split: float,
    random_seed: int,
) -> None:
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source folder not found: {source_dir}")

    target_clean_dir = target_dir / "cleaned"
    target_train_dir = target_dir / "train"
    target_val_dir = target_dir / "val"
    target_clean_dir.mkdir(parents=True, exist_ok=True)
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_val_dir.mkdir(parents=True, exist_ok=True)

    random.seed(random_seed)
    manifest_records: list[tuple[str, str, int, int]] = []
    seen_hashes: dict[str, Path] = {}
    skipped_duplicates = 0

    for label_dir in sorted(source_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        image_paths = [p for p in sorted(label_dir.iterdir()) if is_image_file(p)]
        valid_images = []

        for img_path in image_paths:
            if validate_image(img_path):
                image_hash = file_hash(img_path)
                if image_hash in seen_hashes:
                    skipped_duplicates += 1
                    print(f"Duplicate image skipped: {img_path} (same as {seen_hashes[image_hash]})")
                    continue
                seen_hashes[image_hash] = img_path
                valid_images.append(img_path)
            else:
                print(f"Invalid image skipped: {img_path}")

        if not valid_images:
            print(f"No valid images found for label {label}")
            continue

        random.shuffle(valid_images)
        split_index = int(len(valid_images) * (1.0 - validation_split))
        train_images = valid_images[:split_index]
        val_images = valid_images[split_index:]

        for subset_name, subset_images, subset_target in [
            ("train", train_images, target_train_dir),
            ("val", val_images, target_val_dir),
        ]:
            label_target = subset_target / label
            label_target.mkdir(parents=True, exist_ok=True)
            for source_path in subset_images:
                dest_path = label_target / f"{source_path.stem}.jpg"
                if process_image(source_path, dest_path, output_size):
                    manifest_records.append((str(dest_path.relative_to(target_dir)), label, output_size[0], output_size[1]))

    build_manifest(manifest_records, target_dir / "dataset_manifest.csv")
    print(f"Cleaned dataset created at: {target_dir}")
    print(f"Total images in manifest: {len(manifest_records)}")
    print(f"Duplicate images skipped: {skipped_duplicates}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and prepare the TV_datasets image dataset for model training.")
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "TV_datasets" / "Train",
        help="Source image folder containing class subfolders.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=PROJECT_ROOT / "TV_datasets_cleaned",
        help="Target folder for cleaned and resized images.",
    )
    parser.add_argument("--width", type=int, default=224, help="Output image width.")
    parser.add_argument("--height", type=int, default=224, help="Output image height.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio (0.0-1.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset split.")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    clean_dataset(
        source_dir=args.source,
        target_dir=args.target,
        output_size=(args.width, args.height),
        validation_split=args.val_split,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
