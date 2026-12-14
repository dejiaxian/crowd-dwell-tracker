"""Convert YOLO polygon/segmentation labels to detection bounding boxes."""

from pathlib import Path


DATASET = Path(__file__).resolve().parents[1] / "dataset"
SPLITS = ("train", "val", "test")


def convert_label(label_path: Path) -> int:
    converted_lines: list[str] = []
    converted_count = 0

    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue

        if len(fields) == 5:
            converted_lines.append(line)
            continue

        if len(fields) < 7 or (len(fields) - 1) % 2 != 0:
            raise ValueError(
                f"Invalid label format at {label_path}:{line_number}: expected 5 detection fields or a polygon"
            )

        class_id = fields[0]
        coordinates = [float(value) for value in fields[1:]]
        xs = coordinates[0::2]
        ys = coordinates[1::2]

        if any(value < 0 or value > 1 for value in coordinates):
            raise ValueError(f"Coordinate outside 0..1 at {label_path}:{line_number}")

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min

        converted_lines.append(
            f"{class_id} {center_x:.10f} {center_y:.10f} {width:.10f} {height:.10f}"
        )
        converted_count += 1

    label_path.write_text("\n".join(converted_lines) + ("\n" if converted_lines else ""), encoding="utf-8")
    return converted_count


def main() -> None:
    converted_files = 0
    converted_polygons = 0

    for split in SPLITS:
        labels_dir = DATASET / "labels" / split
        for label_path in labels_dir.glob("*.txt"):
            original = label_path.read_text(encoding="utf-8")
            has_polygon = any(len(line.split()) not in (0, 5) for line in original.splitlines() if line.strip())
            if has_polygon:
                converted_files += 1
                converted_polygons += convert_label(label_path)

    print(f"Converted {converted_polygons} polygons in {converted_files} label files.")


if __name__ == "__main__":
    main()
