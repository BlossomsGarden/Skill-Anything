"""Seed a fresh run with previously computed native bimanual observations."""

from pathlib import Path
import shutil

from ego2skill.tools.io import file_hash, read, write


def seed_tracking(source: Path, target: Path, video: Path) -> None:
    """Copy only camera-space observations, never detector pickles or runtime files.

    Args:
        source: Trusted completed HaWoR directory from another run.
        target: New run's empty HaWoR destination.
        video: Current source video, checked by content before staging.

    Raises:
        ValueError: The marker is incompatible or the source has unsafe paths.

    The normal worker cache check must still match camera intrinsics, configuration,
    code, model fingerprints and interpreter after preparing the new input.
    """
    source = source.resolve(strict=True)
    marker = source / "native_cache.json"
    if marker.is_symlink() or not marker.is_file():
        raise ValueError(f"Missing trusted native cache marker: {marker}")
    key = read(marker)
    if key.get("implementation") != "native_bimanual_camera" or key.get("video_sha256") != file_hash(video):
        raise ValueError(f"Incompatible native cache or source video: {source}")
    target.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for side in ("left", "right"):
        (target / side).mkdir()
        for name in ("wrist_track.npz", "all_hand_meshes.npz", "mano_parameters.npz",
                     "detections.json", "reconstruction_timing.json"):
            path = source / side / name
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError(f"Invalid native tracking artifact: {path}")
            output = target / side / name
            shutil.copyfile(path, output)
            hashes[f"{side}/{name}"] = file_hash(output)
    if read(marker) != key:
        raise ValueError(f"Tracking source changed during copy: {source}")
    write(target / "seed.json", {"source": str(source), "sha256": hashes})
    key["input"] = str((target / "input").resolve())
    write(target / "native_cache.json", key)
