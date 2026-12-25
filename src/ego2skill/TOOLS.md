## Minimal Execution Tools

Read `context.json` with `ego2skill.tools.io.read`. Poses are world metres `[x, y, z, qw, qx, qy, qz]` (unit wxyz quaternion); finger vectors match model actuator order.

```python
from ego2skill.tools.io import read, write, scene
from ego2skill.tools import observe, physics, export

c = read("context.json")
s = scene(c)  # disposable MuJoCo copy (.m, .d, .hand(side), .pose, .distance)
prog = read("program.json")
observe.inspect(c, "scene.json")
observe.source_frame(c["video"], time=1.0, output="src_1s.png")

# Fast prefix physics test (~2-5s; skips mp4 & replay, still renders 3-view keyframes.jpg!):
rep = physics.rollout(c, prog, "trials/t01", initialize=not c.get("continuation", False), end_time=4.5)
export.video("trials/t01", c["video"], c["camera"], c["width"], c["height"], context=c, render_video=False, check_replay=False)

# Full verified run (comparison.mp4 + 3-view keyframes.jpg + exact replay):
rep = physics.rollout(c, prog, "trials/full", initialize=not c.get("continuation", False))
export.video("trials/full", c["video"], c["camera"], c["width"], c["height"], context=c)
```

For a cheap **static** check in the disposable scene, use the actual finger joint order. The pose sampler accepts only wrist arrays of shape (N, 7); it cannot interpolate fingers. Reset the disposable scene between candidates. For continuation do not change the initial state.

```python
import numpy as np
from ego2skill.tools.motion import sample

start = prog["interval"][0]
for side, curve in prog["hands"].items():
    clock = curve["time"]
    wrist = sample(clock, curve["poses"], start)
    fingers = [np.interp(start, clock, column) for column in np.asarray(curve["joints"]).T]
    s.pose(side, wrist[:3], wrist[3:], fingers)
print("worst overlap (m)", max((-contact.dist for contact in s.d.contact), default=0.0))
for name in prog["objects"]:
    body_id = s.m.body(name).id
    print(name, np.flatnonzero(s.m.geom_bodyid == body_id).tolist())
```

Compare the candidate's wrist and finger arrays to the draft before spending a trial. A renamed copy is not a correction. Static contact does not prove dynamic support.

## Program Format
`program.json` contains:
- `interval: [start, end]` and optional positive `execution_speed` (both freely editable; independent of source video length).
- Preserve `objects`, `goals`, `intent_criteria`, `constraints`, phase identities, contact modes and initial support. Retime phases only within the executed interval. Never disable continuity checks.
- `hands: {left/right: {time, poses, joints, joint_names, phases}}`: pure continuous wrist + finger curves (linear pos/joints, SLERP quaternions). Prefer direct smooth wrist + finger trajectories over complex controllers.
- **Physical bottom lines**: unmodified MuJoCo physics, exact `replay` pass, joints within limits, no single-step teleportation jumps (smooth transitions only), and exact continuation start state when `context.continuation` is true.
- For `context.initial_hand_support`, fit initial wrist and fingers around already-supported objects from the first physics step (no artificial pickup).
- Check `direct_forces_N` for the named part itself. `forces_N` aggregates its full subtree, so a child contact also appears on a parent. Never sum those columns or infer direct grasp from the parent total. Both arrays represent simulated compressive normal forces, not measured human forces.

## Core Objectives (All Three Matter)
1. **Stay faithful to the source video & HaWoR trajectory**: Treat `hawor_draft.json` as your motion anchor. Keep hand paths, natural working height (do not lift objects unnecessarily high), wrist orientations, and postures close to the video. Make minimal, local, human-like physical fixes and avoid unintended drops or extra re-pickups.
2. **Accomplish all orchestration goals & intent criteria**: Read `TASK.md` and `context.json` (`plan`). Check `result.json` -> `scene_joints` (all non-hand articulated joints including latches/springs/hinges), `relative_poses_end`, and `goal_checks`.
3. **Clean physics**: Aim for `max_penetration_m <= 0.005` (5 mm), zero warnings, and exact `replay`.

## Progressive Workflow (Prevent Drift)
1. Inspect `trial_00_baseline/result.json` and view `trial_00_baseline/keyframes.jpg` (Source | Sim Ego | Sim 3D Oblique) first. On failure, inspect `baseline_error.json`. The camera-space HaWoR worker requires complete direct observations, not synthetic padding. World-space IK is a scaled estimate, not evidence of contact.
2. Lock down earliest stages first with fast prefix rollouts (`end_time=...`, `render_video=False, check_replay=False`), inspecting `result.json` (`max_penetration_detail`, `scene_joints`, `relative_poses_end`, `hawor_similarity`, `timeline_025s`) and `keyframes.jpg` at milestones.
3. Keep `best_program.json`. Whenever an edit drifts away from the video, drops an object, or worsens physics, revert to `best_program.json` instead of stacking patches on a broken draft.
