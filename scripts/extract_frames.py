"""Extract a systematic sample of frames from a video."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = PROJECT_ROOT / "instructions" / "12876-242487530.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "extracted_frames"


def evenly_spaced_indices(total_frames: int, requested_count: int) -> list[int]:
    """Return evenly spaced frame indices across the complete video."""
    if total_frames <= 0:
        return []

    count = min(requested_count, total_frames)
    if count == 1:
        return [0]

    return [round(index * (total_frames - 1) / (count - 1)) for index in range(count)]


def find_last_visible_frame_index(
    cap: cv2.VideoCapture,
    total_frames: int,
    brightness_threshold: float = 2.0,
) -> int:
    """Find the last frame whose average BGR brightness exceeds the threshold."""
    for frame_index in range(total_frames - 1, -1, -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if not ret:
            continue

        if cv2.mean(frame)[0] > brightness_threshold:
            return frame_index

    return total_frames - 1


def extract_frames(video_path: Path, output_dir: Path, frame_count: int) -> list[dict[str, object]]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Unable to determine the video frame count")

    if frame_count <= 0:
        cap.release()
        raise ValueError("Frame count must be greater than zero")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove JPGs left by a previous extraction with a larger --count value.
    for stale_image in output_dir.glob("frame_*.jpg"):
        stale_image.unlink()

    last_visible_index = find_last_visible_frame_index(cap, total_frames)
    usable_frame_count = last_visible_index + 1
    selected_indices = evenly_spaced_indices(usable_frame_count, frame_count)
    selected_set = set(selected_indices)

    manifest: list[dict[str, object]] = []
    sample_number = 1

    # Reset after the backward brightness scan, then decode sequentially.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    for frame_index in range(usable_frame_count):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index not in selected_set:
            continue

        filename = f"frame_{sample_number:04d}_source_{frame_index:06d}.jpg"
        output_path = output_dir / filename

        if not cv2.imwrite(str(output_path), frame):
            cap.release()
            raise RuntimeError(f"Unable to write frame: {output_path}")

        manifest.append({
            "sample_number": sample_number,
            "source_frame_index": frame_index,
            "timestamp_seconds": frame_index / fps if fps > 0 else 0,
            "filename": filename,
        })
        sample_number += 1

    cap.release()

    manifest_path = output_dir / "frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["sample_number", "source_frame_index", "timestamp_seconds", "filename"],
        )
        writer.writeheader()
        writer.writerows(manifest)

    print(f"Source video: {video_path}")
    print(f"Video frames: {total_frames}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames extracted: {len(manifest)}")
    print(f"Images folder: {output_dir}")
    print(f"Manifest: {manifest_path}")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract evenly spaced frames from a video.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Path to the source video")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--count", type=int, default=200, help="Number of frames to extract")
    args = parser.parse_args()

    extract_frames(args.video.resolve(), args.output.resolve(), args.count)


if __name__ == "__main__":
    main()
