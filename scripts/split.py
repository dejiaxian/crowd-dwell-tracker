"""Re-split a YOLO dataset into train/valid/test partitions."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Any

import yaml


DEFAULT_SOURCE = Path(
    r"C:\Users\User\Downloads\People Detection.v2i.yolo26_filtered"
)
SPLIT_NAMES = ("train", "valid", "test")
SPLIT_RATIOS = (0.7, 0.2, 0.1)
IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def collect_image_label_pairs(source: Path) -> list[tuple[Path, Path, Path]]:
    pairs: list[tuple[Path, Path, Path]] = []

    for split_name in SPLIT_NAMES:
        split = source / split_name
        images_dir = split / "images"
        labels_dir = split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(
                f"Expected both images/ and labels/ folders in {split}"
            )

        images = [
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        ]
        image_label_paths = {
            image.relative_to(images_dir).with_suffix(".txt") for image in images
        }
        label_paths = {
            label.relative_to(labels_dir)
            for label in labels_dir.rglob("*.txt")
            if label.is_file()
        }
        missing_labels = image_label_paths - label_paths
        orphan_labels = label_paths - image_label_paths
        if missing_labels or orphan_labels:
            raise ValueError(
                f"Unmatched images/labels in {split}: "
                f"{len(missing_labels)} images have no label and "
                f"{len(orphan_labels)} labels have no image."
            )

        for image in images:
            relative_path = image.relative_to(images_dir)
            label = labels_dir / relative_path.with_suffix(".txt")
            pairs.append((image, label, relative_path))

    if not pairs:
        raise ValueError(f"No images found in {source}")
    return pairs


def split_counts(total: int) -> tuple[int, int, int]:
    exact_counts = [total * ratio for ratio in SPLIT_RATIOS]
    counts = [int(count) for count in exact_counts]
    remainder = total - sum(counts)
    remainder_order = sorted(
        range(len(SPLIT_RATIOS)),
        key=lambda index: (-(exact_counts[index] - counts[index]), index),
    )
    for index in remainder_order[:remainder]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def load_dataset_config(data_file: Path) -> dict[str, Any]:
    with data_file.open(encoding="utf-8") as file:
        config: Any = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {data_file}")
    return config


def create_splits(source: Path, output: Path, seed: int) -> tuple[int, int, int]:
    source = source.resolve()
    output = output.resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {source}")
    if source == output or source in output.parents:
        raise ValueError("Choose an output folder outside the source dataset")
    if output.exists():
        raise FileExistsError(
            f"Output folder already exists: {output}. Choose another path or move it first."
        )

    config = load_dataset_config(source / "data.yaml")
    pairs = collect_image_label_pairs(source)
    random.Random(seed).shuffle(pairs)

    train_count, valid_count, test_count = split_counts(len(pairs))
    assignments = (
        ("train", pairs[:train_count]),
        ("valid", pairs[train_count : train_count + valid_count]),
        ("test", pairs[train_count + valid_count :]),
    )

    for split_name, split_pairs in assignments:
        paths = [
            relative_path.with_suffix(".txt")
            for _, _, relative_path in split_pairs
        ]
        if len(paths) != len(set(paths)):
            raise ValueError(
                f"Duplicate label paths would collide in the {split_name} split"
            )

    output.mkdir(parents=True)
    for split_name, split_pairs in assignments:
        for image, label, relative_path in split_pairs:
            output_images = output / split_name / "images" / relative_path
            output_labels = output / split_name / "labels" / relative_path.with_suffix(
                ".txt"
            )
            output_images.parent.mkdir(parents=True, exist_ok=True)
            output_labels.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, output_images)
            shutil.copy2(label, output_labels)

    config.update(
        {
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
        }
    )
    config.pop("valid", None)
    with (output / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)

    return train_count, valid_count, test_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Randomly split all existing YOLO pairs into 70:20:10 subsets."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Dataset containing train/, valid/, and test/ (default: filtered dataset)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output folder (defaults to <source-name>_70_20_10 beside the source)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42)",
    )
    args = parser.parse_args()

    output = args.output or args.source.with_name(f"{args.source.name}_70_20_10")
    counts = create_splits(args.source, output, args.seed)
    print(f"New dataset saved to: {output.resolve()}")
    print(
        f"Split counts: train={counts[0]}, valid={counts[1]}, test={counts[2]} "
        f"(total={sum(counts)})"
    )


if __name__ == "__main__":
    main()