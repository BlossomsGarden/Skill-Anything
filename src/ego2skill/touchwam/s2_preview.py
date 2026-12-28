"""Sample a source-bound visual preview from 100 provisional S2 identities.

The contact sheet is for human inspection only. Building it never makes a
visual decision or changes a trial's review state.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import uuid

import cv2
import numpy as np


SOURCE_COUNT = 100
PREVIEW_COUNT = 10
FRAME_SHAPE = (1800, 1260, 3)
PANEL_WIDTH = 840
PANEL_HEIGHT = 1200
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _apportion(counts: Counter[str], total: int, minimum: int, seed: int,
               scope: str) -> dict[str, int]:
    """Allocate proportional quotas with stable, seeded remainder ties."""
    names = sorted(counts)
    if total < len(names) * minimum or total > sum(counts.values()):
        raise ValueError(f"Cannot allocate {total} preview rows across {scope}")
    quotas = {name: minimum for name in names}
    remaining = total - sum(quotas.values())
    while remaining:
        weight = sum(counts[name] for name in names if quotas[name] < counts[name])
        if not weight:
            raise ValueError(f"Insufficient distinct rows across {scope}")
        shares = {name: remaining * counts[name] / weight
                  for name in names if quotas[name] < counts[name]}
        floors = {name: min(counts[name] - quotas[name], int(share))
                  for name, share in shares.items()}
        floor_total = sum(floors.values())
        if floor_total:
            for name, amount in floors.items():
                quotas[name] += amount
            remaining -= floor_total
            continue
        ranked = sorted(shares, key=lambda name: (-(shares[name] % 1),
                                                  _digest([seed, scope, name])))
        quotas[ranked[0]] += 1
        remaining -= 1
    return quotas


def _validate_rows(rows: list[dict]) -> list[dict]:
    if len(rows) != SOURCE_COUNT:
        raise ValueError(f"Expected exactly {SOURCE_COUNT} selected identities, got {len(rows)}")
    identities = []
    seen_trials: set[Path] = set()
    seen_trajectories: set[str] = set()
    seen_physical: dict[str, set[str]] = {field: set() for field in
                                         ("control", "scene", "scenario")}
    family_strata: dict[str, str] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Selected identity {index} is not an object")
        trial_name = row.get("trial")
        stratum = row.get("stratum")
        family = row.get("family")
        trajectory = row.get("trajectory")
        if (not isinstance(trial_name, str) or not trial_name
                or not isinstance(stratum, str) or not stratum
                or not isinstance(family, str) or not family
                or not isinstance(trajectory, str) or not SHA256.fullmatch(trajectory)):
            raise ValueError(f"Selected identity {index} lacks trial/stratum/family/trajectory")
        trial = Path(trial_name).expanduser().resolve(strict=True)
        if not trial.is_dir() or trial in seen_trials or trajectory in seen_trajectories:
            raise ValueError(f"Repeated or invalid selected physical identity: {trial}")
        if ("visual_review" in row or "visual_sha256" in row
                or row.get("visual_verdict", "unverified") != "unverified"):
            raise ValueError(f"Expected a provisional unverified identity: {trial}")
        if family in family_strata and family_strata[family] != stratum:
            raise ValueError(f"Family occurs in multiple strata: {family}")
        for field in ("control", "scene", "scenario"):
            if field in row and (not isinstance(row[field], str)
                                 or not SHA256.fullmatch(row[field])):
                raise ValueError(f"Invalid {field} digest for {trial}")
            if field in row:
                if row[field] in seen_physical[field]:
                    raise ValueError(f"Repeated physical {field} identity: {trial}")
                seen_physical[field].add(row[field])
        seen_trials.add(trial)
        seen_trajectories.add(trajectory)
        family_strata[family] = stratum
        identities.append(dict(row, trial=str(trial)))
    return identities


def _sample(rows: list[dict], seed: int) -> list[dict]:
    strata = Counter(row["stratum"] for row in rows)
    if len(strata) > PREVIEW_COUNT:
        raise ValueError("More strata than preview panels; cannot cover every stratum")
    stratum_quotas = _apportion(strata, PREVIEW_COUNT, 1, seed, "stratum")
    families: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    selected = []
    for stratum in sorted(stratum_quotas):
        counts = Counter({family: len(group) for family, group in families.items()
                          if group[0]["stratum"] == stratum})
        quota = stratum_quotas[stratum]
        family_quotas = _apportion(counts, quota, int(quota >= len(counts)), seed,
                                   f"family:{stratum}")
        for family in sorted(family_quotas):
            ranked = sorted(families[family],
                            key=lambda row: (_digest([seed, row["trajectory"]]),
                                             row["trajectory"]))
            selected.extend(ranked[:family_quotas[family]])
    selected.sort(key=lambda row: (_digest([seed, "panel", row["trajectory"]]),
                                   row["trajectory"]))
    if len(selected) != PREVIEW_COUNT or len({row["trajectory"] for row in selected}) != PREVIEW_COUNT:
        raise ValueError("Preview did not select ten distinct physical identities")
    return selected


def _panel(frame: np.ndarray, row: dict, number: int) -> np.ndarray:
    panel = np.full((PANEL_HEIGHT + 150, PANEL_WIDTH, 3), 245, dtype=np.uint8)
    cv2.putText(panel, f"#{number:02d}  {row['stratum']}  |  VISUAL: UNVERIFIED",
                (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    cv2.putText(panel, row["family"][:86], (16, 65), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (30, 30, 30), 1)
    panel[75:75 + PANEL_HEIGHT] = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT),
                                             interpolation=cv2.INTER_AREA)
    cv2.putText(panel, f"trajectory {row['trajectory'][:16]}  image {row['image_sha256'][:16]}",
                (16, PANEL_HEIGHT + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (20, 20, 20), 1)
    cv2.putText(panel, f"source: {Path(row['trial']).name}",
                (16, PANEL_HEIGHT + 132), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (20, 20, 20), 1)
    return panel


def build_preview(output: Path, rows: list[dict], seed: int) -> dict[str, Path]:
    """Publish ten deterministic provisional panels and their source manifest.

    Sampling uses proportional stratum quotas and family quotas, preferring at
    least one row per family when that stratum has enough panels. It is
    independent of the later train/validation split. Every image remains
    explicitly unverified; no visual verdict is inferred or written to trials.

    Args:
        output: New or existing output directory. Matching partial outputs
            from an interrupted publication are completed without overwrites.
        rows: Exactly 100 selected coverage identities containing ``trial``,
            ``stratum``, ``family`` and the trajectory SHA-256 ``trajectory``.
        seed: Integer controlling deterministic quota ties and row ordering.

    Returns:
        Paths under ``output`` keyed by ``manifest`` and ``contact_sheet``.

    Raises:
        ValueError: Selection, source hashes or six-time, three-view image
            shape is invalid.
        FileExistsError: An output artifact exists with different contents.
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Preview seed must be an integer")
    identities = _validate_rows(rows)
    selected = _sample(identities, seed)
    selected_by_trajectory = {row["trajectory"]: number
                              for number, row in enumerate(selected, 1)}
    panels = []
    entries_by_number = {}
    source_bindings = []
    for row in identities:
        trial = Path(row["trial"])
        trajectory_path = trial / "trajectory.npz"
        evidence_path = trial / "evidence.json"
        image_path = trial / "keyframes.jpg"
        trajectory_hash = _hash(trajectory_path)
        evidence_bytes = evidence_path.read_bytes()
        evidence_hash = sha256(evidence_bytes).hexdigest()
        evidence = json.loads(evidence_bytes)
        number = selected_by_trajectory.get(row["trajectory"])
        image_bytes = image_path.read_bytes() if number is not None else None
        image_hash = (sha256(image_bytes).hexdigest() if image_bytes is not None
                      else _hash(image_path))
        if (trajectory_hash != row["trajectory"] or not isinstance(evidence, dict)
                or evidence.get("trajectory.npz") != trajectory_hash
                or evidence.get("keyframes.jpg") != image_hash):
            raise ValueError(f"Changed or incomplete preview evidence: {trial}")
        source_bindings.append(dict(trial=str(trial), stratum=row["stratum"],
                                    family=row["family"], trajectory=trajectory_hash,
                                    evidence_sha256=evidence_hash, image_sha256=image_hash))
        if number is None or image_bytes is None:
            continue
        frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != FRAME_SHAPE:
            raise ValueError(f"Expected six 300x1260 three-view frames in {image_path}")
        entry = dict(index=number, trial=str(trial), stratum=row["stratum"],
                     family=row["family"], trajectory=row["trajectory"],
                     trajectory_path=str(trajectory_path), evidence_path=str(evidence_path),
                     evidence_sha256=evidence_hash, keyframes_path=str(image_path),
                     image_sha256=image_hash, visual_verdict="unverified")
        for field in ("control", "scene", "scenario"):
            if field in row:
                entry[field] = row[field]
        entries_by_number[number] = entry
        panels.append((number, _panel(frame, entry, number)))
    entries = [entries_by_number[number] for number in range(1, PREVIEW_COUNT + 1)]
    panels = [panel for _, panel in sorted(panels)]
    sheet = np.vstack([np.hstack(panels[:5]), np.hstack(panels[5:])])
    success, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise OSError("Could not encode preview contact sheet")
    sheet_bytes = encoded.tobytes()
    output = Path(output)
    preview_path = output / "preview.json"
    sheet_path = output / "contact-sheet.jpg"
    if output.is_symlink() or preview_path.is_symlink() or sheet_path.is_symlink():
        raise FileExistsError(f"Linked preview output is not allowed: {output}")
    manifest = dict(schema="s2_physical_preview_v1", seed=seed,
                    source_count=SOURCE_COUNT, count=PREVIEW_COUNT,
                    source_rows_sha256=_digest(identities),
                    source_bindings=source_bindings,
                    source_bindings_sha256=_digest(source_bindings),
                    stratum_counts=dict(sorted(Counter(row["stratum"] for row in entries).items())),
                    family_counts=dict(sorted(Counter(row["family"] for row in entries).items())),
                    contact_sheet=str(sheet_path.absolute()),
                    contact_sheet_sha256=sha256(sheet_bytes).hexdigest(),
                    visual_verdict="unverified", items=entries)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n").encode()
    if ((sheet_path.exists() and sheet_path.read_bytes() != sheet_bytes)
            or (preview_path.exists() and preview_path.read_bytes() != manifest_bytes)):
        raise FileExistsError(f"Different preview output already exists: {output}")
    if sheet_path.exists() and preview_path.exists():
        return {"manifest": preview_path, "contact_sheet": sheet_path}
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / "tmp"
    scratch_created = not scratch.exists()
    scratch.mkdir(mode=0o700, exist_ok=True)
    staging = scratch / f"s2_preview_{uuid.uuid4().hex}"
    staging.mkdir(mode=0o700, exist_ok=False)
    staged_sheet = staging / "contact-sheet.jpg"
    staged_preview = staging / "preview.json"
    published_sheet = False
    try:
        with staged_sheet.open("xb") as destination:
            destination.write(sheet_bytes)
        with staged_preview.open("xb") as destination:
            destination.write(manifest_bytes)
        if not sheet_path.exists():
            os.link(staged_sheet, sheet_path)
            published_sheet = True
        if not preview_path.exists():
            os.link(staged_preview, preview_path)
        if (sheet_path.read_bytes() != sheet_bytes
                or preview_path.read_bytes() != manifest_bytes):
            raise FileExistsError(f"Concurrent preview output differs: {output}")
    except BaseException:
        if published_sheet:
            sheet_path.unlink()
        raise
    finally:
        staged_sheet.unlink(missing_ok=True)
        staged_preview.unlink(missing_ok=True)
        staging.rmdir()
        if scratch_created:
            scratch.rmdir()
    return {"manifest": preview_path, "contact_sheet": sheet_path}


def main() -> None:
    """Build the provisional human preview from selected coverage identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True,
                        help="Frozen provisional coverage.json containing 100 identities")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    coverage = json.loads(args.coverage.read_text())
    if not isinstance(coverage, dict) or not isinstance(coverage.get("identities"), list):
        parser.error("Expected coverage.json with an identities list")
    print(build_preview(args.output, coverage["identities"], args.seed))


if __name__ == "__main__":
    main()
