"""Analyze a demonstrated task before physical authoring and data planning.

The saved JSON is a planning contract, not evidence of simulated success or a
dataset recipe. Explicit run criteria retain precedence over inferred outcomes.
Downstream stages must validate candidate variations physically.
"""

import re
from pathlib import Path

from ego2skill.tools.io import write


TASK_AXES = frozenset({
    "object_geometry", "mechanism", "initial_state", "object_configuration",
    "contact_strategy", "robot_configuration",
})
VISUAL_AXES = frozenset({"appearance", "lighting", "camera"})
BOTTLE_FACTORS = {
    "placement": frozenset({"initial_state"}),
    "fill_mass": frozenset({"object_configuration"}),
    "bottle_cap_variant": frozenset({"object_geometry", "object_configuration"}),
    "support_height": frozenset({"object_geometry"}),
    "support_color": frozenset({"appearance"}),
    "support_friction": frozenset({"mechanism", "contact_strategy"}),
    "ready_pose": frozenset({"robot_configuration"}),
}


def bottle_host_execution() -> dict:
    """Describe deferred collection and optional program learning from matched caches.

    Returns:
        A fresh JSON template. The host supplies paths for the argv placeholders
        after the reconstructed asset passes its independent mechanism checks.
        The heuristic route freezes one controller before paired holdout
        evaluation. The collection manifest describes the enriched route.
    """
    from ego2skill.heuristic.feedback.supervision import contract as feedback_contract

    assets = ["--scene-xml", "{workspace}/simulation/scene.xml", "--robot-xml", "{robot_xml}"]
    source = ["--video", "{workspace}/source/video.mp4", *assets, "--phases", "{phases}",
              "--tracks", "{tracks}", "--touch", "{touch}"]
    return {
        "executor": "host",
        "auto_run": False,
        "prerequisites": ["scene_handoff", "independent_bottle_probe", "source_hash_match"],
        "argv": [
            "python", "-m", "ego2skill.sim.bottle_pipeline", "--enriched",
            *source, "--output", "{output}",
        ],
        "heuristic_learning": {
            "search_argv": [
                "python", "-m", "ego2skill.sim.bottle_pipeline", "--heuristic", "--search",
                *source, "--seed", "{development_seed}", "--trials", "{trials}",
                "--output", "{output}/search",
            ],
            "learn_argv": [
                "python", "-m", "ego2skill.heuristic.learning", *assets,
                "--initial", "{output}/search/policy.json", "--trials", "{trials}",
                "--rounds", "{rounds}", "--llm-config", "{llm_config}",
                "--holdout-seed", "{holdout_seed}", "--holdout-trials", "{holdout_trials}",
                "--output", "{output}/learning",
            ],
            "frozen_policy": "{output}/learning/policy.json",
            "paired_evaluation": "{output}/learning/holdout/manifest.json",
            "feedback": {
                "before_development": feedback_contract(),
                "validated_plan": "{output}/feedback/planning/contract.json",
                "learn_argv": [
                    "python", "-m", "ego2skill.heuristic.learning", *assets, "--feedback",
                    "--initial", "{output}/search/policy.json", "--trials", "{trials}",
                    "--rounds", "{rounds}", "--llm-config", "{llm_config}",
                    "--holdout-seed", "{holdout_seed}", "--holdout-trials", "{holdout_trials}",
                    "--output", "{output}/feedback",
                ],
                "frozen_policy": "{output}/feedback/policy.json",
                "paired_evaluation": "{output}/feedback/holdout/manifest.json",
            },
        },
        "manifest": {
            "path": "{output}/episodes/manifest.json",
            "schema": "bottle_s2_episodes_v2",
            "target": 100,
            "require_complete": True,
            "training_ready": False,
            "acceptance_details": "enrichment",
            "required_contract": "pinch_recovery_v2",
            "required_pass": "enrichment.passed",
            "resume_match": ["seed", "ready_distribution", "enrichment.contract"],
        },
        "physical_audit": {
            "reference_first": True,
            "replay_hz": 1000,
            "required_flags": ["robot_demo_validated", "replay_passed"],
            "required_stages": [
                "stabilize", "twist", "lift", "carry", "place", "withdraw",
                "bottle_stable", "ready_pose", "head_framing",
            ],
            "checks": [
                "collision_free_ik", "joint_and_control_limits", "force_and_saturation_limits",
                "passive_objects", "return_to_episode_initial_qpos", "unique_physics_and_controls",
                "fill_and_scenario_coverage", "ready_pose_coverage",
            ],
        },
        "enrichment": {
            "population": "accepted",
            "minimum_source": "enrichment.contract.minimum",
            "report_fields": ["contract", "counts", "missing", "unique_plans", "passed"],
            "on_unmet_target": "incomplete",
            "regrasp": {
                "applies_to": "nonreference",
                "groups": ["recovered", "direct"],
                "trigger": "insufficient_two_finger_contact_before_twist",
                "signal": "simulated_cap_normal_force_n",
                "channels": ["right_thumb_cap", "right_index_cap"],
                "same_episode": True,
                "sequence": ["release", "regrip", "twist"],
                "decision": "require 30 consecutive ms at or above 0.1 N per finger in a 40 ms window",
                "verify_on_replay": ["decision", "release", "reacquisition_before_twist"],
                "trial_evidence": ["feedback.decision_ms", "feedback.regrasp", "pinch_audit.before_ms",
                                   "pinch_audit.released_ms", "pinch_audit.after_ms", "pinch_audit.passed"],
                "on_failure": "reject_episode",
                "exclude": ["reset_retry", "scheduled_stroke", "source_annotation"],
            },
            "action_diversity": {
                "strokes": [4, 5, 6],
                "groups": ["strokes_4", "strokes_5", "strokes_6"],
                "required_unique_plans": 100,
                "plan_axes": ["approach_y", "support_angle", "support_height", "pinch_start",
                              "pinch_depth", "pinch_sweep", "strokes", "stroke_s", "place_x", "place_y"],
                "exclude": ["appearance_only", "ready_pose_only", "control_hash_only"],
            },
            "hard_joint_coverage": {
                "same_episode": True,
                "far": {"field": "xy_m[0]", "op": ">=", "value": 0.0225},
                "high": {"field": "table_height_m", "op": ">=", "value": 0.06},
                "far_high": {"all_of": ["far", "high"]},
                "near_empty": {"field": "water_fill_fraction", "op": "<", "value": 0.1},
                "grid": {"x_edges_m": [-0.045, -0.0225, 0, 0.0225, 0.045],
                         "table_edges_m": [0, 0.02, 0.04, 0.06, 0.08],
                         "minimum_per_cell": 2},
                "target_deficits": ["far_high", "near_empty", "high", "far"],
            },
        },
    }


def sequence_sheet(video: Path, destination: Path, count: int = 16) -> dict:
    """Save a chronological RGB overview without loading simulation dependencies.

    Args:
        video: Source video to sample, retaining its original frame clock.
        destination: JPEG path inside the staged source evidence directory.
        count: Number of evenly spaced frames in the overview.

    Returns:
        Absolute sheet path and the source frame indices shown in it.

    Raises:
        ValueError: The video cannot be decoded or the sample count is invalid.
    """
    import cv2
    import numpy as np

    if count < 2:
        raise ValueError("Sequence sheet needs at least two samples")
    capture = cv2.VideoCapture(str(video))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not capture.isOpened() or total < 1 or fps <= 0 or width < 1 or height < 1:
            raise ValueError(f"Cannot decode video: {video}")
        indices = [round(index * (total - 1) / (count - 1)) for index in range(count)]
        positions = {}
        for position, frame_index in enumerate(indices):
            positions.setdefault(frame_index, []).append(position)
        tile_width = 400
        tile_height = max(1, round(height * tile_width / width))
        sheet = np.full((((count + 3) // 4) * (tile_height + 28), 4 * tile_width, 3),
                        245, dtype=np.uint8)
        for frame_index in range(total):
            if not capture.grab():
                raise ValueError(f"Cannot decode source frame {frame_index}")
            if frame_index not in positions:
                continue
            success, frame = capture.retrieve()
            if not success:
                raise ValueError(f"Cannot decode source frame {frame_index}")
            resized = cv2.resize(frame, (tile_width, tile_height))
            for position in positions[frame_index]:
                top = (position // 4) * (tile_height + 28)
                left = (position % 4) * tile_width
                sheet[top:top + tile_height, left:left + tile_width] = resized
                cv2.putText(sheet, f"{frame_index / fps:.3f}s  frame {frame_index}",
                            (left + 7, top + tile_height + 20), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (20, 20, 20), 1, cv2.LINE_AA)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), sheet):
            raise OSError(f"Cannot save source sequence: {destination}")
        return {"path": str(destination.resolve()), "sampled_frames": indices}
    finally:
        capture.release()


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value.strip()


def _texts(value: object, field: str, minimum: int = 1) -> list[str]:
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{field} needs at least {minimum} entries")
    return [_text(item, f"{field}[{index}]") for index, item in enumerate(value)]


def validate(answer: dict, task_focus: str = "", *, reuse: bool = False) -> dict:
    """Validate task evidence and actionable, nonvisual diversity requirements.

    Args:
        answer: One task-analysis JSON object returned by the planning agent.
        task_focus: Optional authoritative run criteria used to identify the task.
        reuse: Allow the Harness to supply the ready pose for verified legacy
            bottle-opening plans that predate this seventh factor.

    Returns:
        The same analysis with validated axes and seven factors for bottles.
        Only bottle opening receives a host-owned execution contract.

    Raises:
        ValueError: Required observations, criteria or meaningful variation axes
            are missing or malformed.
    """
    if not isinstance(answer, dict) or type(answer.get("schema_version")) is not int or answer["schema_version"] != 1:
        raise ValueError("Expected task analysis schema_version 1")
    for field in ("task_type", "task_goal", "inferred_success_condition"):
        _text(answer.get(field), field)
    _texts(answer.get("observed_sequence"), "observed_sequence")
    _texts(answer.get("evidence"), "evidence")
    _texts(answer.get("uncertainties"), "uncertainties", minimum=0)
    plan = answer.get("generalization_plan")
    if not isinstance(plan, dict):
        raise ValueError("generalization_plan must be an object")
    _texts(plan.get("task_invariants"), "task_invariants")
    axes = plan.get("diversity_axes")
    if not isinstance(axes, list):
        raise ValueError("diversity_axes must be a list")
    categories = set()
    names = set()
    bottle_factors = set()
    for index, axis in enumerate(axes):
        if not isinstance(axis, dict):
            raise ValueError(f"diversity_axes[{index}] must be an object")
        category = _text(axis.get("category"), f"diversity_axes[{index}].category")
        if category not in TASK_AXES | VISUAL_AXES:
            factor = axis.get("bottle_factor")
            label = f" for bottle_factor {factor}" if factor is not None else ""
            raise ValueError(f"Unknown diversity category{label}: {category}")
        variable = _text(axis.get("variable"), f"diversity_axes[{index}].variable")
        name = (category, variable.casefold())
        if name in names:
            raise ValueError(f"Duplicate diversity axis: {variable}")
        names.add(name)
        variations = _texts(axis.get("variations"), f"diversity_axes[{index}].variations", minimum=2)
        if len({variation.casefold() for variation in variations}) != len(variations):
            raise ValueError(f"Duplicate variation for {variable}")
        for field in ("task_relevance", "feasibility_check", "success_check"):
            _text(axis.get(field), f"diversity_axes[{index}].{field}")
        factor = axis.get("bottle_factor")
        if factor is not None:
            factor = _text(factor, f"diversity_axes[{index}].bottle_factor")
            if factor not in BOTTLE_FACTORS:
                raise ValueError(f"Unknown bottle_factor: {factor}")
            if factor in bottle_factors:
                raise ValueError(f"Duplicate bottle_factor: {factor}")
            if category not in BOTTLE_FACTORS[factor]:
                raise ValueError(f"bottle_factor {factor} cannot use category {category}")
            bottle_factors.add(factor)
        if category in TASK_AXES:
            categories.add(category)
    if len(categories) < 2:
        raise ValueError("Require two distinct task-specific diversity categories beyond appearance, camera and lighting")
    task_description = " ".join((answer["task_type"], answer["task_goal"],
                                 *answer["observed_sequence"], task_focus)).replace("_", " ").lower()
    bottle = re.search(r"\bbottles?\b|瓶盖", task_description)
    # Commands belong to the Harness, including when reusing a prior analysis.
    opening = re.search(r"\b(?:unscrew|uncap|open)\w*|拧瓶盖|拧开|打开|旋开|取下|脱离", task_description)
    cap_removal = (re.search(r"\bcaps?\b", task_description)
                   and re.search(r"\b(?:remov|separat|detach|clear)\w*", task_description))
    missing = BOTTLE_FACTORS.keys() - bottle_factors
    if bottle and missing:
        if (reuse and (opening or cap_removal) and missing == {"ready_pose"}
                and len(axes) == 6 and "host_execution" not in answer):
            ready = {
                "source": "host_legacy_upgrade",
                "bottle_factor": "ready_pose",
                "category": "robot_configuration",
                "variable": "Episode-specific mirrored hand ready pose",
                "variations": ["vary reach and spacing", "vary height and mirrored yaw"],
                "task_relevance": "Vary the approach from an independent start for each scene.",
                "feasibility_check": "Verify collision-free IK, head framing and no initial grasp.",
                "success_check": "Return all 58 joints to this episode's starting pose after placement.",
            }
            upgraded = dict(plan, diversity_axes=[*axes, ready])
            return validate(dict(answer, generalization_plan=upgraded), task_focus)
        raise ValueError("Bottle task requires planned bottle_factor axes: "
                         + ", ".join(sorted(missing)))
    if bottle and (opening or cap_removal):
        answer["host_execution"] = bottle_host_execution()
    else:
        answer.pop("host_execution", None)
    return answer


def prompt(task_focus: str = "") -> str:
    """Request a video-grounded task classification and generalization contract.

    Args:
        task_focus: Optional run-specific context to verify against the frames.

    Returns:
        A no-tools JSON request suitable for the single-request Harness turn.
    """
    focus = ("Explicit run criteria (authoritative for task success; verify the described "
             f"motion against RGB and flag conflicts as uncertainty): {task_focus}\n") if task_focus else ""
    return (
        "Analyze the attached chronological source frames and separate object reference photos "
        "before any simulation or data planning. Photos constrain visible shape only; "
        "they do not measure hidden mechanism, mass or forces. "
        "Do not use tools. Return exactly one JSON object with schema_version:1, "
        "task_type (short open-vocabulary action class), task_goal, observed_sequence "
        "(ordered observable actions), evidence (frame-grounded observations), "
        "inferred_success_condition (observable final state, advisory when explicit criteria "
        "are supplied), uncertainties (possibly empty), and "
        "generalization_plan:{task_invariants:[strings],diversity_axes:[axes]}. "
        "Each axis has category, variable, variations (at least two concrete alternative "
        "conditions, with units or named options when supported), task_relevance (why success "
        "is sensitive to it), feasibility_check (how to establish a physically valid instance), "
        "and success_check (how the same task outcome is tested). Allowed categories: "
        + ", ".join(sorted(TASK_AXES | VISUAL_AXES)) + ". "
        "Require at least two distinct task-specific nonvisual categories: vary task geometry, "
        "mechanics, initial state, object configuration, contact strategy or robot configuration "
        "where supported. Lighting, camera and cosmetic changes alone do not count. Preserve "
        "the task goal and contact/mechanism invariants. Do not invent measured dimensions, "
        "force thresholds, policy success or training data. State uncertain mechanisms as "
        "hypotheses, and make candidate variations conditional on physical checks. "
        "For a bottle task, explicitly plan seven distinct axes, each tagged with its "
        "bottle_factor: placement (initial_state: stable supported bottle positions), "
        "fill_mass (object_configuration: plausible fill and mass states), "
        "bottle_cap_variant (object_geometry or object_configuration: independently "
        "vary bottle body height and radius as well as compatible neck and cap options; "
        "keep thread pitch, cap fit and engagement matched), support_height "
        "(object_geometry: reachable "
        "and stable support heights), support_color (appearance: color of the support itself, "
        "not background), and support_friction (mechanism or contact_strategy: support "
        "contact and slip conditions), and ready_pose (robot_configuration: vary the "
        "two hands' symmetric, naturally open, forward-reaching resting positions around "
        "the chest). Keep the photographed reference posture as the unaugmented anchor; "
        "each other episode samples one joint left/right resting configuration from its "
        "seed and index, varying common palm depth, half-width, height and mirrored "
        "orientation while retaining small natural finger curl. Both hands must return "
        "to their OWN episode's starting joint configuration. Reject unreachable, "
        "colliding, out-of-frame or visually occluded endpoint poses using the native "
        "robot head camera; do not move the camera to make a candidate pass. Give at "
        "least two concrete candidate conditions per "
        "factor and explain the physical feasibility and task outcome check for each. "
        "For body shape changes, recompute dry mass, COM and inertia and the fill-dependent "
        "water capacity, mass and inertia from the changed geometry. Check both bottle-body "
        "and cap grasp size, height, approach clearance and robot reach before contact trials; "
        "retain full robot IK, collision and force checks downstream. Select task-relevant "
        "physical combinations across geometry, fill, placement and contacts rather than "
        "counting appearance-only repeats as independent demonstrations. "
        "For bottle-cap opening, plan the downstream checks in the existing axes. "
        "On insufficient thumb and index contact before twisting, release and regrasp "
        "in the same episode. Verify the trigger, release and restored pinch from simulated "
        "finger-to-cap forces on independent replay. Reject failed recovery. "
        "Vary approach, support and pinch geometry, 4/5/6 twist strokes, timing and placement. "
        "Plan hard joint coverage on accepted episodes. Target the far_high deficit where "
        "xy_m[0] >= 0.0225 m and table_height_m >= 0.06 m in the same episode. "
        "Separately target near_empty with water_fill_fraction < 0.1. Require at least two "
        "successes per cell of the 4 by 4 X-offset and table-elevation grid. Use only counts from "
        "full physical replay. The Harness supplies host_execution "
        "for ego2skill.sim.bottle_pipeline --enriched, 100 accepted demonstrations and "
        "manifest['enrichment']. Leave commands and outcomes to the host. "
        "Treat unobserved fill, mass, dimensions, friction and compatibility as hypotheses "
        "to check, never as measurements from RGB. Keep physical variations central; "
        "support color is secondary and generic background changes cannot replace them. "
        "Separate the demonstrated outcome from optional later actions. If explicit run "
        "criteria specify the sole success condition, do not add secondary actions to it. "
        + focus
    )


def generate(agent: object, work: Path, images: list[Path], task_focus: str = "") -> dict:
    """Save one validated task analysis for downstream authoring and planning.

    Args:
        agent: DeepSeek session exposing ``ask(prompt, images=...)``.
        work: Authoring workspace that owns the durable task contract.
        images: Chronologically ordered RGB samples of the source video.
        task_focus: Optional authoritative run criteria, distinct from visual evidence.

    Returns:
        The validated plan also persisted as ``task_analysis.json``.

    Raises:
        ValueError: The agent omits required task or bottle planning details;
            no analysis artifact is written.
    """
    answer = agent.ask(prompt(task_focus), images=images)
    analysis = validate(answer, task_focus)
    if task_focus.strip():
        analysis["explicit_run_criteria"] = task_focus.strip()
        analysis["acceptance_source"] = "explicit_run_criteria"
    else:
        analysis["acceptance_source"] = "inferred_success_condition"
    write(work / "task_analysis.json", analysis)
    return analysis
