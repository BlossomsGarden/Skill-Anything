"""Render independent Bench2Dex-shaped RGB views of the bimanual stand scene."""

import mujoco
import numpy as np


_HEIGHT = 256
_WIDTH = 320
_WRISTS = ("left__left_hand_C_MC", "right__right_hand_C_MC")
_EYE_LOCAL = np.array((0.11, 0.0, -0.045))
_TARGET_LOCAL = np.array((0.0, 0.0, 0.14))
_UP_LOCAL = np.array((0.0, 0.0, 1.0))


class Views:
    """Own one offscreen renderer for the main and two wrist-following views.

    The camera order matches Bench2Dex's stereo-left, left-wrist and right-wrist
    observations. The existing ``ego`` camera supplies the main scene view;
    wrist cameras have fixed poses relative to each Sharpa palm base. The caller owns
    the model and data and must update kinematics before sampling.

    Attributes:
        model: MuJoCo model used by the renderer and incoming data.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        """Validate the calibrated bimanual scene and allocate offscreen GL."""
        self.model = model
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ego") < 0:
            raise ValueError("The bimanual scene must contain an ego camera")
        self._hands = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in _WRISTS)
        if any(index < 0 for index in self._hands):
            raise ValueError(f"The bimanual scene must contain both Sharpa palm bases: {_WRISTS}")
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, _WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, _HEIGHT)
        self._renderer = mujoco.Renderer(model, width=_WIDTH, height=_HEIGHT)

    def sample(self, data: mujoco.MjData) -> np.ndarray:
        """Render current state as RGB uint8 ``(3, 256, 320, 3)``.

        Args:
            data: Forwarded MuJoCo state belonging to ``model``. No physics step
                or changes to joint positions are performed.

        Returns:
            Independent copies in main, left wrist, right wrist order.

        Raises:
            RuntimeError: The renderer has been closed.
            ValueError: The incoming state has an incompatible model layout.
        """
        if self._renderer is None:
            raise RuntimeError("Views is closed")
        if data.qpos.shape != (self.model.nq,) or data.xpos.shape[0] != self.model.nbody:
            raise ValueError("Data does not match the rendering model")
        frames = np.empty((3, _HEIGHT, _WIDTH, 3), dtype=np.uint8)
        self._renderer.update_scene(data, camera="ego")
        frames[0] = self._renderer.render()
        for index, wrist in enumerate(self._hands, start=1):
            origin = data.xpos[wrist]
            rotation = data.xmat[wrist].reshape(3, 3)
            eye = origin + rotation @ _EYE_LOCAL
            target = origin + rotation @ _TARGET_LOCAL
            forward = target - eye
            forward /= np.linalg.norm(forward)
            up = rotation @ _UP_LOCAL
            up -= np.dot(up, forward) * forward
            up /= np.linalg.norm(up)
            self._renderer.update_scene(data, camera="ego")
            for camera in self._renderer.scene.camera:
                camera.pos[:] = eye
                camera.forward[:] = forward
                camera.up[:] = up
                camera.frustum_top = camera.frustum_near * 0.8
                camera.frustum_bottom = -camera.frustum_top
                camera.frustum_center = 0
            frames[index] = self._renderer.render()
        return frames

    def close(self) -> None:
        """Release offscreen GL resources; repeated calls are harmless."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
