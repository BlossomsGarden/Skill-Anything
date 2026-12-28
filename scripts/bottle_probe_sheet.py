"""Compose five selected bottle asset-probe before/after images with clear provenance."""

import argparse
import json
from pathlib import Path


def render(manifest: Path, output: Path) -> None:
    """Render the selected physical asset checks without labeling them robot demos.

    Args:
        manifest: Completed bottle asset campaign manifest with five selections.
        output: Destination contact-sheet PNG.

    Raises:
        ValueError: The campaign or its selected render evidence is incomplete.
    """
    from PIL import Image, ImageDraw

    record = json.loads(manifest.read_text())
    selected = record.get("selected_visualizations", [])
    if (record.get("complete") is not True or record.get("visualizations_complete") is not True
            or record.get("robot_demo_validated") is not False or len(selected) != 5):
        raise ValueError("Expected five complete asset probes, not robot demonstrations")
    accepted = {item["probe_id"]: item for item in record["accepted"]}
    sheet = Image.new("RGB", (1280, 2120), "#f7f8fa")
    draw = ImageDraw.Draw(sheet)
    draw.text((30, 18), "Five seeded samples from 100 passing BOTTLE ASSET probes", fill="#17324d")
    draw.text((30, 42), "Direct-load cap tests with a bottle fixture. NOT dual-arm episodes or training data.",
              fill="#9b2c2c")
    draw.text((30, 68), "left: before twist   |   right: after measured cap clearance", fill="#333333")
    for row, item in enumerate(selected):
        probe = accepted[item["probe_id"]]
        factors = probe["factors"]
        if item.get("robot_demo_validated") is not False or len(item.get("renders", [])) != 2:
            raise ValueError(f"Incomplete selected probe {item.get('probe_id')}")
        top = 102 + row * 400
        heading = (f"Probe {item['probe_id']:03d} | {factors['variant']} | "
                   f"fill {factors['water_fill_fraction']:.2f} | "
                   f"XY ({factors['xy_m'][0]:+.3f}, {factors['xy_m'][1]:+.3f}) m | "
                   f"table +{factors['table_height_m']:.3f} m | "
                   f"friction x{factors['table_friction_scale']:.2f}")
        draw.text((30, top), heading, fill="#17324d")
        for column, filename in enumerate(item["renders"]):
            image_path = Path(filename)
            if not image_path.is_file():
                raise ValueError(f"Missing probe render: {image_path}")
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                image.thumbnail((600, 355))
                sheet.paste(image, (30 + column * 620, top + 25))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> None:
    """Render a campaign's seeded sample sheet from CLI paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.manifest, arguments.output)


if __name__ == "__main__":
    main()
