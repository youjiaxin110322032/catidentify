"""Prepare the ear/noear image folders for a classifier."""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = ("ear", "noear")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "validation", "test")
PADDING_COLOR = (114, 114, 114)


def preprocess_image(image: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize a BGR image into a square canvas without changing its aspect ratio."""
    if size <= 0:
        raise ValueError("size must be a positive integer")
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image must be a non-empty three-channel BGR image")

    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)

    canvas = np.full((size, size, 3), PADDING_COLOR, dtype=np.uint8)
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


def augment_image(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply mild geometric and brightness/contrast changes to one BGR image."""
    height, width = image.shape[:2]
    augmented = cv2.flip(image, 1) if rng.random() < 0.5 else image.copy()

    angle = rng.uniform(-12.0, 12.0)
    scale = rng.uniform(0.9, 1.1)
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    augmented = cv2.warpAffine(
        augmented,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=PADDING_COLOR,
    )

    contrast = rng.uniform(0.85, 1.15)
    brightness = rng.uniform(-18, 18)
    return cv2.addWeighted(augmented, contrast, augmented, 0, brightness)


def _group_key(path: Path) -> str:
    match = re.fullmatch(r"(\d{8})_\d{3}", path.stem)
    return match.group(1) if match else path.name


def _split_paths(paths: list[Path], rng: random.Random) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for path in paths:
        groups.setdefault(_group_key(path), []).append(path)
    if len(groups) < 3:
        raise ValueError("Each class needs at least 3 distinct groups for train/validation/test splits")

    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    test_count = max(1, round(len(shuffled_groups) * 0.1))
    validation_count = max(1, round(len(shuffled_groups) * 0.1))
    if test_count + validation_count >= len(shuffled_groups):
        raise ValueError("Not enough groups to create non-empty train/validation/test splits")

    train_end = len(shuffled_groups) - test_count - validation_count
    validation_end = train_end + validation_count
    group_splits = {
        "train": shuffled_groups[:train_end],
        "validation": shuffled_groups[train_end:validation_end],
        "test": shuffled_groups[validation_end:],
    }
    return {
        split: [path for group in split_groups for path in groups[group]]
        for split, split_groups in group_splits.items()
    }


def prepare_dataset(
    input_root: Path,
    output_root: Path,
    *,
    image_size: int = 224,
    augmentations_per_image: int = 2,
    seed: int = 42,
) -> dict[str, int]:
    """Create stratified splits and augment only training images."""
    if image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if augmentations_per_image < 0:
        raise ValueError("augmentations_per_image cannot be negative")
    if output_root.exists():
        raise FileExistsError(f"Output directory already exists: {output_root}")

    input_root = input_root.resolve()
    classes: dict[str, list[Path]] = {}
    for class_name in CLASS_NAMES:
        class_dir = input_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No supported images found in {class_dir}")
        classes[class_name] = paths

    rng = random.Random(seed)
    split_by_class = {
        name: _split_paths(paths, rng) for name, paths in classes.items()
    }

    output_root.mkdir(parents=True)
    counts = {split: 0 for split in SPLITS}
    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=("output_path", "source_path", "class", "split", "augmented"),
        )
        writer.writeheader()

        for class_name in CLASS_NAMES:
            for split in SPLITS:
                split_dir = output_root / split / class_name
                split_dir.mkdir(parents=True)
                for index, source_path in enumerate(split_by_class[class_name][split]):
                    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not decode image: {source_path}")
                    processed = preprocess_image(image, image_size)
                    source_relative = source_path.relative_to(input_root)

                    output_name = f"{index:05d}_{source_path.stem}"
                    original_path = split_dir / f"{output_name}.jpg"
                    if not cv2.imwrite(str(original_path), processed):
                        raise OSError(f"Could not write image: {original_path}")
                    writer.writerow(
                        {
                            "output_path": original_path.relative_to(output_root),
                            "source_path": source_relative,
                            "class": class_name,
                            "split": split,
                            "augmented": False,
                        }
                    )
                    counts[split] += 1

                    if split == "train":
                        for augmentation_index in range(augmentations_per_image):
                            augmented_path = split_dir / (
                                f"{output_name}_aug_{augmentation_index + 1:02d}.jpg"
                            )
                            augmented = augment_image(processed, rng)
                            if not cv2.imwrite(str(augmented_path), augmented):
                                raise OSError(f"Could not write image: {augmented_path}")
                            writer.writerow(
                                {
                                    "output_path": augmented_path.relative_to(output_root),
                                    "source_path": source_relative,
                                    "class": class_name,
                                    "split": split,
                                    "augmented": True,
                                }
                            )
                            counts[split] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "processed_dataset",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--augmentations-per-image", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = prepare_dataset(
        args.input_dir,
        args.output_dir,
        image_size=args.image_size,
        augmentations_per_image=args.augmentations_per_image,
        seed=args.seed,
    )
    print(f"Prepared dataset at {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
