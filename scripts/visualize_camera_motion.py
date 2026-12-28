"""Plot RGB-estimated source camera motion without treating it as object motion."""

import argparse
import json
from pathlib import Path


def render(evidence: Path, output: Path) -> None:
    """Render image-plane camera-motion evidence from a reconstruction run.

    Args:
        evidence: JSON with one cumulative estimate per source frame.
        output: Destination PNG. The plot reports pixels/degrees, not metric pose.

    Raises:
        ValueError: Evidence lacks a complete finite source-frame series.
    """
    from PIL import Image, ImageDraw
    import math

    record = json.loads(evidence.read_text())
    series = record.get("cumulative", [])
    count = record.get("n_frames")
    if not isinstance(count, int) or len(series) != count:
        raise ValueError("Camera evidence must cover every source frame")
    indices = [item["frame_id"] for item in series]
    values = [[float(item[key]) for key in ("dx_px", "dy_px", "rot_deg")]
              for item in series]
    if indices != list(range(count)) or not all(math.isfinite(value)
                                               for row in values for value in row):
        raise ValueError("Camera frame indices and estimates must be finite and contiguous")
    canvas = Image.new("RGB", (1280, 660), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((70, 20), "RGB-estimated camera motion - NOT bottle motion", fill="#222222")
    panels = [(65, 100, 1210, 335), (65, 380, 1210, 610)]
    for panel, columns, title in ((panels[0], ((0, "#0b7285"), (1, "#e67700")),
                                  "Image translation (px) | teal: X, orange: Y"),
                                 (panels[1], ((2, "#5f3dc4"),),
                                  "Image rotation (degrees) | purple")):
        left, top, right, bottom = panel
        draw.rectangle(panel, outline="#b9bec5", width=2)
        draw.text((left + 8, top + 8), title, fill="#222222")
        numbers = [values[index][column] for index in indices for column, _ in columns]
        lower, upper = min(numbers), max(numbers)
        padding = max(1e-3, (upper - lower) * 0.08)
        lower -= padding
        upper += padding
        for column, color in columns:
            points = [(left + 6 + index * (right - left - 12) / max(1, count - 1),
                       bottom - 12 - (values[index][column] - lower) * (bottom - top - 42)
                       / (upper - lower)) for index in indices]
            draw.line(points, fill=color, width=2)
        draw.text((right - 115, top + 8), f"max {upper:.1f}", fill="#555555")
        draw.text((right - 115, bottom - 22), f"min {lower:.1f}", fill="#555555")
    draw.text((65, 624), "Frame 0 to 530 | planar homography evidence; metric 6-DoF calibration remains uncertain",
              fill="#555555")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    """Parse a saved evidence path and produce its camera-motion PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.evidence, arguments.output)


if __name__ == "__main__":
    main()
