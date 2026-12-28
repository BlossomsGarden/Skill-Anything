"""Render time-aligned S2 hand, bottle and cap views from a 1 kHz rollout."""

from contextlib import ExitStack
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image


_FPS = 20
_MAX_FRAMES = 400
_ELEVATION = -22.0
_INK = (17, 26, 37)


def _keyframes(distances: np.ndarray) -> set[int]:
    """Keep the endpoints, approach and closest pinch, then fill temporal gaps."""
    last = len(distances) - 1
    closest = int(distances.argmin())
    selected = {0, closest, last}
    near = np.flatnonzero(distances <= distances[closest] + 0.025)
    for index in (int(near[0]), int(near[-1])):
        if min(abs(index - other) for other in selected) >= max(1, last // 16):
            selected.add(index)
    while len(selected) < min(6, len(distances)):
        ordered = sorted(selected)
        gap = int(np.argmax(np.diff(ordered)))
        selected.add((ordered[gap] + ordered[gap + 1]) // 2)
    return selected


def _overview(camera: mujoco.MjvCamera, points: np.ndarray, tangent: float) -> None:
    """Fit both hands and the object to a front view, allowing for perspective."""
    camera.azimuth = 180
    camera.elevation = _ELEVATION
    camera.lookat[:] = (points.min(axis=0) + points.max(axis=0)) / 2
    forward, sideways, vertical = (points - camera.lookat).T
    tilt = np.deg2rad(-_ELEVATION)
    depth = forward * np.cos(tilt) + vertical * np.sin(tilt)
    height = vertical * np.cos(tilt) - forward * np.sin(tilt)
    extent = np.maximum(np.abs(sideways) * 0.75, np.abs(height))
    camera.distance = np.max(depth + (extent + 0.07) / tangent)


def _view(renderer: mujoco.Renderer, options: mujoco.MjvOption, data: mujoco.MjData,
          camera: mujoco.MjvCamera) -> np.ndarray:
    """Reduce glare on the white finger meshes in the render scene only."""
    renderer.update_scene(data, camera=camera, scene_option=options)
    for light in renderer.scene.lights[:renderer.scene.nlight]:
        light.diffuse[:] *= 0.55
        light.specular[:] *= 0.35
    return renderer.render()


def _frame(renderer: mujoco.Renderer, options: mujoco.MjvOption, data: mujoco.MjData,
           hands: list[int], bottle_height: float, tangent: float) -> np.ndarray:
    """Compose an overview and two synchronized, object-relative detail views."""
    bottle = data.body("bottle")
    cap = data.body("cap")
    axis = bottle.xmat.reshape(3, 3)[:, 2]
    neck = bottle.xpos + axis * bottle_height
    barrel = bottle.xpos + axis * (0.57 * bottle_height)
    points = np.vstack((data.xpos[hands], bottle.xpos, neck, cap.xpos))
    camera = mujoco.MjvCamera()
    _overview(camera, points, tangent)
    overview = _view(renderer, options, data, camera)
    details = []
    for target, distance, azimuth, elevation in (
        (cap.xpos, 0.19, 235, -40),
        (barrel, 0.28, 200, -14),
    ):
        camera.lookat[:] = target
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation
        detail = _view(renderer, options, data, camera)
        details.append(cv2.resize(detail, (320, 240), interpolation=cv2.INTER_AREA))

    frame = np.hstack((overview, np.vstack(details)))
    frame[:, 638:642] = _INK
    frame[238:242, 640:] = _INK
    for label, left, top in (
        (f"SIM   {data.time:.3f} s", 12, 12),
        ("CAP", 652, 12),
        ("BODY", 652, 252),
    ):
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = cv2.getTextSize(label, font, 0.55, 1)[0][0]
        cv2.rectangle(frame, (left, top), (left + width + 16, top + 28), _INK, -1)
        cv2.putText(frame, label, (left + 8, top + 20), font, 0.55,
                    (248, 250, 252), 1, cv2.LINE_AA)
    return frame


def render_preview(model: mujoco.MjModel, states: np.ndarray, output: Path) -> None:
    """Write keyframes.jpg and preview.mp4 from the supplied S2 positions.

    Args:
        model: Compiled model from build_bottle_s2 with the rollout's geometry.
        states: Finite qpos array of shape (N, 72), starting at zero milliseconds
            with one row per millisecond. A single initial pose is sufficient.
        output: Existing directory for the contact sheet and 20 fps H.264 clip.
            Clips longer than 20 seconds are condensed. Labels show source time.

    Raises:
        ValueError: The model or state array violates the position contract.
        FileExistsError: A preview file already exists.
        OSError: The preview cannot be written.
    """
    if model.nq != 72 or states.ndim != 2 or states.shape[1] != model.nq or not len(states):
        raise ValueError(f"Expected S2 qpos (N, 72), got {states.shape} for nq={model.nq}")
    if not np.isfinite(states).all():
        raise ValueError("Preview qpos must be finite")
    video = output / "preview.mp4"
    sheet = output / "keyframes.jpg"
    if video.exists() or sheet.exists():
        raise FileExistsError(f"Preview already exists in {output}")

    last = len(states) - 1
    count = min(_MAX_FRAMES, 1 + (last * _FPS + 999) // 1000)
    steps = np.rint(np.linspace(0, last, count)).astype(int)
    data = mujoco.MjData(model)
    hands = [model.body(f"{side}_{link}").id for side in ("left", "right")
             for link in ("hand_C_MC", "thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP")]
    tips = [model.body(f"right_{finger}_DP").id for finger in ("thumb", "index")]
    distances = np.empty(count)
    for index, step in enumerate(steps):
        data.qpos[:] = states[step]
        mujoco.mj_kinematics(model, data)
        offsets = data.xpos[tips] - data.body("cap").xpos
        distances[index] = np.linalg.norm(offsets, axis=1).max()
    selected = _keyframes(distances)
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[3:] = 0
    tangent = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
    bottle_height = float(model.body("cap").pos[2] - model.body("bottle").pos[2])
    tiles = []
    with ExitStack() as cleanup:
        video.touch(exist_ok=False)
        cleanup.callback(video.unlink, missing_ok=True)
        with mujoco.Renderer(model, height=480, width=640) as renderer, imageio.get_writer(
            video, fps=_FPS, codec="libx264", quality=8
        ) as writer:
            for index, step in enumerate(steps):
                data.qpos[:] = states[step]
                data.time = step / 1000
                mujoco.mj_forward(model, data)
                frame = _frame(renderer, options, data, hands, bottle_height, tangent)
                writer.append_data(frame)
                if index in selected:
                    tiles.append(cv2.copyMakeBorder(frame, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=_INK))
        if not video.stat().st_size:
            raise OSError(f"Empty video at {video}")
        columns = 2 if len(tiles) % 2 == 0 else 1
        rows = [np.hstack(tiles[start:start + columns]) for start in range(0, len(tiles), columns)]
        with sheet.open("xb") as destination:
            cleanup.callback(sheet.unlink, missing_ok=True)
            Image.fromarray(np.vstack(rows)).save(destination, format="JPEG", quality=95)
        cleanup.pop_all()
