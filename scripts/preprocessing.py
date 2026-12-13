"""Create a filtered YOLO dataset containing only selected people classes."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import yaml


DEFAULT_SOURCE = Path(r"C:\Users\User\Downloads\People Detection.v2i.yolo26")
TARGET_CLASSES = {"pedestrian", "pedestrians", "people", "person", "persons"}
IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
VALIDATION_SPLITS = {"val", "valid", "validation"}


def load_class_names(data_file: Path) -> list[str]:
    with data_file.open(encoding="utf-8") as file:
        metadata: Any = yaml.safe_load(file)

    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a YAML mapping in {data_file}")

    names = metadata.get("names")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names

    if isinstance(names, dict):
        try:
            indexed_names = sorted((int(index), name) for index, name in names.items())
        except (TypeError, ValueError) as error:
            raise ValueError("Class names must use integer indexes") from error

        if [index for index, _ in indexed_names] != list(range(len(indexed_names))):
            raise ValueError("Class indexes in data.yaml must start at 0 and be contiguous")
        if all(isinstance(name, str) for _, name in indexed_names):
            return [name for _, name in indexed_names]

    raise ValueError(f"Could not read a list of class names from {data_file}")


def find_split_directories(source: Path) -> list[Path]:
    splits = [
        path
        for path in source.iterdir()
        if path.is_dir()
        and (path / "images").is_dir()
        and (path / "labels").is_dir()
    ]
    if not splits:
        raise ValueError(f"No split folders containing images/ and labels/ found in {source}")
    return sorted(splits)


def split_yaml_key(split_name: str) -> str:
    normalized_name = split_name.casefold()
    return "val" if normalized_name in VALIDATION_SPLITS else normalized_name


def filter_dataset(source: Path, output: Path) -> tuple[int, int]:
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

    class_names = load_class_names(source / "data.yaml")
    target_ids = {
        index
        for index, name in enumerate(class_names)
        if name.strip().casefold() in TARGET_CLASSES
    }
    if not target_ids:
        raise ValueError(f"None of the target classes were found in {source / 'data.yaml'}")

    filtered_names = [
        name for index, name in enumerate(class_names) if index in target_ids
    ]
    remapped_ids = {
        original_id: new_id
        for new_id, original_id in enumerate(sorted(target_ids))
    }
    splits = find_split_directories(source)

    yaml_paths: dict[str, str] = {}
    for split in splits:
        key = split_yaml_key(split.name)
        if key in yaml_paths:
            raise ValueError(f"More than one split folder maps to data.yaml key {key!r}")
        yaml_paths[key] = f"{split.name}/images"

    output.mkdir(parents=True)
    kept_images = 0
    kept_annotations = 0

    for split in splits:
        images_dir = split / "images"
        labels_dir = split / "labels"
        for image in images_dir.rglob("*"):
            if not image.is_file() or image.suffix.casefold() not in IMAGE_EXTENSIONS:
                continue

            label = labels_dir / image.relative_to(images_dir).with_suffix(".txt")
            if not label.is_file():
                continue

            filtered_lines: list[str] = []
            with label.open(encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    fields = line.split()
                    if not fields:
                        continue
                    if len(fields) < 5:
                        raise ValueError(f"Malformed YOLO annotation at {label}:{line_number}")
                    try:
                        class_id = int(fields[0])
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid class ID at {label}:{line_number}: {fields[0]!r}"
                        ) from error
                    if not 0 <= class_id < len(class_names):
                        raise ValueError(
                            f"Class ID {class_id} is outside data.yaml names at "
                            f"{label}:{line_number}"
                        )
                    if class_id in target_ids:
                        fields[0] = str(remapped_ids[class_id])
                        filtered_lines.append(" ".join(fields))

            if not filtered_lines:
                continue

            relative_image = image.relative_to(split)
            output_image = output / split.name / relative_image
            output_label = (
                output / split.name / "labels" / relative_image.relative_to("images")
            ).with_suffix(".txt")
            output_image.parent.mkdir(parents=True, exist_ok=True)
            output_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, output_image)
            output_label.write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")
            kept_images += 1
            kept_annotations += len(filtered_lines)

    config = {
        **yaml_paths,
        "nc": len(filtered_names),
        "names": filtered_names,
    }
    with (output / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)

    return kept_images, kept_annotations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy images and YOLO labels containing selected people classes."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Source dataset folder (defaults to the Downloads dataset path)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output folder (defaults to <source-name>_filtered beside the source)",
    )
    args = parser.parse_args()

    output = args.output or args.source.with_name(f"{args.source.name}_filtered")
    image_count, annotation_count = filter_dataset(args.source, output)
    print(f"Filtered dataset saved to: {output.resolve()}")
    print(f"Kept {image_count} images and {annotation_count} annotations.")


if __name__ == "__main__":
    main()