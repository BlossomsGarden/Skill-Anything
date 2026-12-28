"""Preserve source-video evidence for task review before reconstruction.

The contact sheet is an observation aid, not a hand track, physics replay, or
proof of task success. Run this in the remote vision environment with OpenCV.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path


def file_hash(path: Path) -> str:
    """Return the SHA-256 digest of the original video bytes."""
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render(video: Path, output: Path, count: int = 12) -> dict:
    """Save evenly spaced source frames and a labelled contact sheet.

    Args:
        video: Original MP4, kept unchanged.
        output: New or empty task-owned directory for evidence.
        count: Number of sampled frames, including both endpoints.

    Returns:
        Manifest containing source hash, clock, frame indices, and preview paths.

    Raises:
        ValueError: The source cannot be decoded or the output is not empty.
    """
    import cv2
    import numpy as np

    if count < 2:
        raise ValueError("count must be at least two")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Evidence directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    try:
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frames < 2 or fps <= 0:
            raise ValueError(f"Cannot decode source clock: {video}")
        indices = sorted({int(value) for value in np.rint(np.linspace(0, frames - 1, count))})
        tiles = []
        samples = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            decoded, frame = capture.read()
            if not decoded:
                raise ValueError(f"Cannot decode frame {index} of {video}")
            preview = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            name = f"frame_{index:05d}.jpg"
            if not cv2.imwrite(str(output / name), preview):
                raise ValueError(f"Cannot write {name}")
            time = round(index / fps, 3)
            label = f"{time:.2f}s  frame {index}"
            cv2.rectangle(preview, (0, 0), (200, 27), (0, 0, 0), -1)
            cv2.putText(preview, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(preview)
            samples.append({"frame": index, "time_seconds": time, "image": name})
        while len(tiles) % 3:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[offset:offset + 3]) for offset in range(0, len(tiles), 3)]
        if not cv2.imwrite(str(output / "contact_sheet.jpg"), np.vstack(rows)):
            raise ValueError("Cannot write contact sheet")
        manifest = {
            "source": str(video.resolve(strict=True)),
            "sha256": file_hash(video),
            "frames": frames,
            "fps": fps,
            "duration_seconds": (frames - 1) / fps,
            "samples": samples,
            "contact_sheet": "contact_sheet.jpg",
            "evidence_level": "source RGB only; no hand tracking or physical validation",
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    finally:
        capture.release()


def main() -> None:
    """Parse paths and create immutable source-evidence files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(render(args.video, args.output, args.count), indent=2))


if __name__ == "__main__":
    main()
