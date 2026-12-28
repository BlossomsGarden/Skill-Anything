"""Read-only observations and geometric success for a free bottle and cap.

The task measures complete axial clearance from the bottle opening. It does not
advance MuJoCo, drive either object, or infer success from twist or rise alone.
Call ``mj_forward`` after changing ``qpos`` before sampling an observation.
"""

from dataclasses import dataclass
import math

import mujoco
import numpy as np


@dataclass(frozen=True)
class BottleObservation:
    """Current cap pose and conservative clearance relative to the bottle.

    Attributes:
        cap_position_bottle_m: Cap body origin in bottle local coordinates (x, y, z), in meters.
        relative_yaw_rad: Cap orientation about the bottle local z axis, in radians.
        axis_alignment: Dot product of the two body local z axes, in [-1, 1].
        clearance_m: Lower bound on the cap's lowest collision point minus the
            bottle's highest collision point along bottle local +z, in meters.
        success: True only when the entire cap collision geometry is above the
            bottle opening plane, i.e. ``clearance_m > 0``.
    """

    cap_position_bottle_m: tuple[float, float, float]
    relative_yaw_rad: float
    axis_alignment: float
    clearance_m: float
    success: bool


def _descendants(model: mujoco.MjModel, root: int) -> set[int]:
    bodies = {root}
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return bodies


class BottleUnscrewingTask:
    """Measure cap clearance for independent, unactuated bottle/cap free bodies.

    Args:
        model: Compiled MuJoCo model with bodies ``bottle`` and ``cap`` and
            their respective ``bottle_free`` and ``cap_free`` free joints.

    Raises:
        ValueError: If required bodies, joints, or collision geometry are
            missing, or an actuator transmits force through either object.

    The opening plane is the highest support of the bottle's collision geoms
    along its current local +z axis. The cap's lowest support includes its full
    collision geometry, including inner walls and lugs. Bounds are computed
    from each geom's transformed local AABB, so they may delay success but
    cannot report clearance while the represented collision shapes overlap
    that plane. The lateral cap position is not used as a success shortcut.
    """

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.bottle_id = self._free_body("bottle", "bottle_free")
        self.cap_id = self._free_body("cap", "cap_free")
        if self.bottle_id == self.cap_id:
            raise ValueError("Bottle and cap must be separate free bodies")
        self._bottle_bodies = _descendants(model, self.bottle_id)
        self._cap_bodies = _descendants(model, self.cap_id)
        if self._bottle_bodies & self._cap_bodies:
            raise ValueError("Bottle and cap body subtrees must be independent")
        self._object_bodies = self._bottle_bodies | self._cap_bodies
        self._check_actuators()

        paired = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
        active = [
            geom for geom in range(model.ngeom)
            if model.geom_contype[geom] or model.geom_conaffinity[geom] or geom in paired
        ]
        self._bottle_geoms = tuple(
            geom for geom in active if int(model.geom_bodyid[geom]) in self._bottle_bodies
        )
        self._cap_geoms = tuple(
            geom for geom in active if int(model.geom_bodyid[geom]) in self._cap_bodies
        )
        if not self._bottle_geoms or not self._cap_geoms:
            raise ValueError("Bottle and cap each need collision geometry")
        for geom in self._bottle_geoms + self._cap_geoms:
            aabb = model.geom_aabb[geom]
            if (int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
                    or not np.isfinite(aabb).all() or np.any(aabb[3:] <= 0)):
                raise ValueError(f"Collision geom {geom} has no finite local AABB")

    def _free_body(self, body_name: str, joint_name: str) -> int:
        model = self.model
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if (body < 0 or joint < 0 or int(model.jnt_bodyid[joint]) != body
                or int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE)
                or int(model.body_parentid[body]) != 0
                or int(model.body_jntnum[body]) != 1):
            raise ValueError(f"Expected world-child body {body_name} with free joint {joint_name}")
        return body

    def _tendon_on_object(self, tendon: int) -> bool:
        model = self.model
        for wrap in range(int(model.tendon_adr[tendon]),
                          int(model.tendon_adr[tendon] + model.tendon_num[tendon])):
            kind = int(model.wrap_type[wrap])
            target = int(model.wrap_objid[wrap])
            if kind == int(mujoco.mjtWrap.mjWRAP_JOINT):
                body = int(model.jnt_bodyid[target])
            elif kind == int(mujoco.mjtWrap.mjWRAP_SITE):
                body = int(model.site_bodyid[target])
            elif kind in (int(mujoco.mjtWrap.mjWRAP_SPHERE),
                          int(mujoco.mjtWrap.mjWRAP_CYLINDER)):
                body = int(model.geom_bodyid[target])
            elif kind in (int(mujoco.mjtWrap.mjWRAP_NONE),
                          int(mujoco.mjtWrap.mjWRAP_PULLEY)):
                continue
            else:
                raise ValueError(f"Cannot validate tendon wrap type {kind}")
            if body in self._object_bodies:
                return True
        return False

    def _check_actuators(self) -> None:
        model = self.model
        joint_types = (int(mujoco.mjtTrn.mjTRN_JOINT),
                       int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
        site_types = (int(mujoco.mjtTrn.mjTRN_SITE),
                      int(mujoco.mjtTrn.mjTRN_SLIDERCRANK))
        for actuator in range(model.nu):
            kind = int(model.actuator_trntype[actuator])
            targets = model.actuator_trnid[actuator]
            if kind in joint_types:
                attached = int(model.jnt_bodyid[targets[0]]) in self._object_bodies
            elif kind in site_types:
                attached = any(
                    int(model.site_bodyid[site]) in self._object_bodies
                    for site in targets if site >= 0
                )
            elif kind == int(mujoco.mjtTrn.mjTRN_BODY):
                attached = int(targets[0]) in self._object_bodies
            elif kind == int(mujoco.mjtTrn.mjTRN_TENDON):
                attached = self._tendon_on_object(int(targets[0]))
            else:
                raise ValueError(f"Cannot validate actuator transmission {kind}")
            if attached:
                raise ValueError(f"Actuator {actuator} controls bottle or cap")

    def observe(self, data: mujoco.MjData) -> BottleObservation:
        """Read current body and geom transforms without changing simulation state.

        Args:
            data: MuJoCo data for this model, with current forward kinematics.

        Returns:
            Relative cap pose and conservative axial clearance. Success is
            strictly positive full collision clearance along bottle local +z.

        Raises:
            ValueError: If current kinematics or derived clearance are nonfinite.
        """
        model = self.model
        bottle_pos = data.xpos[self.bottle_id]
        cap_pos = data.xpos[self.cap_id]
        bottle_rot = data.xmat[self.bottle_id].reshape(3, 3)
        cap_rot = data.xmat[self.cap_id].reshape(3, 3)
        relative_pos = bottle_rot.T @ (cap_pos - bottle_pos)
        relative_rot = bottle_rot.T @ cap_rot
        axis = bottle_rot[:, 2]

        def support(geom: int) -> tuple[float, float]:
            direction = data.geom_xmat[geom].reshape(3, 3).T @ axis
            aabb = model.geom_aabb[geom]
            center = float(axis @ data.geom_xpos[geom] + direction @ aabb[:3])
            radius = float(np.abs(direction) @ aabb[3:])
            return center - radius, center + radius

        cap_bottom = min(support(geom)[0] for geom in self._cap_geoms)
        bottle_top = max(support(geom)[1] for geom in self._bottle_geoms)
        clearance = cap_bottom - bottle_top
        yaw = math.atan2(float(relative_rot[1, 0]), float(relative_rot[0, 0]))
        alignment = float(axis @ cap_rot[:, 2])
        if not np.isfinite(relative_pos).all() or not all(map(math.isfinite,
                (clearance, yaw, alignment))):
            raise ValueError("Bottle/cap kinematics or clearance are nonfinite")
        return BottleObservation(
            cap_position_bottle_m=tuple(float(value) for value in relative_pos),
            relative_yaw_rad=yaw,
            axis_alignment=alignment,
            clearance_m=clearance,
            success=clearance > 0.0,
        )

    def is_success(self, data: mujoco.MjData) -> bool:
        """Return true only after all cap collision geometry clears the opening."""
        return self.observe(data).success
