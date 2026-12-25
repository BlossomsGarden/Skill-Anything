"""Render a saved bimanual MuJoCo trajectory into single-view RGB observations."""

import argparse
from pathlib import Path

import mujoco
import numpy as np


IMAGE_SIZE = 224
FRAME_RATE = 30


def _frame_indices(time_s: np.ndarray) -> np.ndarray:
    """Choose source frames nearest to a 30 Hz grid without repeating frames."""
    targets = time_s[0] + np.arange(
        int(np.floor((time_s[-1] - time_s[0]) * FRAME_RATE + 1e-9)) + 1
    ) / FRAME_RATE
    following = np.searchsorted(time_s, targets, side="left")
    following = np.minimum(following, len(time_s) - 1)
    preceding = np.maximum(following - 1, 0)
    nearest = np.where(
        targets - time_s[preceding] <= time_s[following] - targets,
        preceding,
        following,
    )
    return np.unique(nearest).astype(np.int64)


def _camera(model: mujoco.MjModel, requested: str | None) -> int | str | mujoco.MjvCamera:
    """Use an embedded camera, or the model's default free viewpoint."""
    if requested is not None:
        if requested == "free":
            selected = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, selected)
            return selected
        if requested.isdecimal():
            camera_id = int(requested)
            if camera_id >= model.ncam:
                raise ValueError(f"Camera index {camera_id} is outside 0..{model.ncam - 1}")
            return camera_id
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, requested) < 0:
            raise ValueError(f"Unknown model camera: {requested}")
        return requested
    if model.ncam:
        return 0
    selected = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, selected)
    return selected


def render(
    model_path: Path,
    trajectory_path: Path,
    output: Path,
    preview: bool = False,
    camera: str | None = None,
) -> tuple[Path, Path | None]:
    """Render trajectory states without advancing the MuJoCo simulation.

    Args:
        model_path: Saved scene.mjb with the placed bimanual robot and camera.
        trajectory_path: NPZ with qpos (N, 68) and increasing time_s (N,) in seconds.
        output: Directory for images.npz and, optionally, preview.mp4. Existing
            output files are never replaced.
        preview: Encode the selected RGB frames into a 30 fps MP4.
        camera: Optional model camera name or zero-based index; ``free`` selects
            MuJoCo's default free viewpoint. By default use the first model camera.

    Returns:
        Paths to images.npz and the optional preview.mp4. The NPZ contains
        uint8 rgb (T, 224, 224, 3) and int64 indices (T,) into the original
        trajectory, sampled nearest to a 30 Hz grid with no duplicate frames.

    Raises:
        ValueError: The model, trajectory, or selected camera is incompatible.
        FileExistsError: An output file already exists.
    """
    model = mujoco.MjModel.from_binary_path(str(model_path))
    if model.nq != 68:
        raise ValueError(f"Expected 68 model qpos values, got {model.nq}")
    with np.load(trajectory_path, allow_pickle=False) as archive:
        qpos = archive["qpos"]
        time_s = archive["time_s"]
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) == 0:
        raise ValueError(f"Expected nonempty qpos (N, {model.nq}), got {qpos.shape}")
    if time_s.shape != (len(qpos),):
        raise ValueError(f"Expected time_s ({len(qpos)},), got {time_s.shape}")
    if not np.isfinite(qpos).all() or not np.isfinite(time_s).all():
        raise ValueError("qpos and time_s must contain only finite values")
    if np.any(np.diff(time_s) <= 0):
        raise ValueError("time_s must be strictly increasing")

    indices = _frame_indices(time_s)
    selected_camera = _camera(model, camera)
    images_path = output / "images.npz"
    preview_path = output / "preview.mp4" if preview else None
    if images_path.exists() or (preview_path is not None and preview_path.exists()):
        raise FileExistsError(f"Output already exists in {output}")

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, IMAGE_SIZE)
    model.vis.global_.offheight = max(model.vis.global_.offheight, IMAGE_SIZE)
    data = mujoco.MjData(model)
    images = np.empty((len(indices), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    with mujoco.Renderer(model, width=IMAGE_SIZE, height=IMAGE_SIZE) as renderer:
        for output_index, source_index in enumerate(indices):
            data.qpos[:] = qpos[source_index]
            data.time = float(time_s[source_index])
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=selected_camera)
            images[output_index] = renderer.render()

    output.mkdir(parents=True, exist_ok=True)
    if preview_path is not None:
        import imageio.v2 as imageio

        with preview_path.open("xb"):
            pass
        try:
            with imageio.get_writer(
                preview_path, fps=FRAME_RATE, codec="libx264", macro_block_size=1
            ) as writer:
                for frame in images:
                    writer.append_data(frame)
        except Exception:
            preview_path.unlink()
            raise
    created_images = False
    try:
        with images_path.open("xb") as destination:
            created_images = True
            np.savez_compressed(destination, rgb=images, indices=indices)
    except Exception:
        if created_images:
            images_path.unlink()
        if preview_path is not None:
            preview_path.unlink()
        raise
    return images_path, preview_path


def main() -> None:
    """Render a saved scene and trajectory from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Saved scene.mjb")
    parser.add_argument("--trajectory", type=Path, required=True, help="Saved trajectory.npz")
    parser.add_argument("--output", type=Path, required=True, help="Destination directory")
    parser.add_argument("--camera", help="Model camera name/index, or free")
    parser.add_argument("--preview", action="store_true", help="Also encode preview.mp4")
    args = parser.parse_args()
    render(args.model, args.trajectory, args.output, args.preview, args.camera)


if __name__ == "__main__":
    main()
