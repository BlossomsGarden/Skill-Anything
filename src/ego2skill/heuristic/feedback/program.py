"""Compile model-authored stage guards and recovery choices into a bounded policy."""

from dataclasses import asdict, dataclass
from math import hypot, isfinite

from .. import policy, program


LIMITS = {
    "twist": {"slip_mm_s": (0.1, 40), "grip": (0.5, 1), "offset_mm": (1, 15)},
    "probe": {"rise_mm": (14, 35), "grip": (0.9, 1), "guard_mm": (32, 42)},
    "carry": {"min_load_n": (0.1, 5), "grip": (0.9, 1)},
}


@dataclass(frozen=True)
class Twist:
    """Detect loaded slip or loss of grip, optionally including lateral drift."""

    slip_mm_s: float
    grip: float
    combine: str
    on_failure: str
    offset_mm: float | None = None


@dataclass(frozen=True)
class Probe:
    """Require elevated, loaded contacts before allowing horizontal travel."""

    rise_mm: float
    grip: float
    on_failure: str
    guard_mm: float | None = None


@dataclass(frozen=True)
class Carry:
    """Check sustained force on the weaker digit before transport."""

    min_load_n: float
    grip: float
    on_failure: str


@dataclass(frozen=True)
class Feedback:
    """Finite transition table. Only the first failed probe can loop to twist."""

    twist: Twist
    probe: Probe
    carry: Carry

    def decide(self, stage: str, signals: dict[str, float], stroke: int, planned: int) -> str:
        """Choose the next action from a closed observation window.

        Args:
            stage: One of twist, probe or carry.
            signals: Two-pad summary in millimetres, mm/s, newtons and fractions.
            stroke: One-based index of the most recently executed forward sweep.
            planned: Number of primary sweeps before the first lift attempt.

        Returns:
            Action selected by the guard, subject to the one-retry limit.
        """
        if not all(isfinite(value) for value in signals.values()):
            raise ValueError("Invalid contact signal")
        grip = signals["grip"]
        if stage == "twist":
            rule = self.twist
            slip = signals["slip_mm_s"] >= rule.slip_mm_s
            weak = grip < rule.grip
            if rule.offset_mm is not None:
                weak |= hypot(signals["dx_mm"], signals["dy_mm"]) >= rule.offset_mm
            trigger = (slip or weak) if rule.combine == "any" else (slip and weak)
            if grip == 0 or trigger:
                return rule.on_failure
            return "continue"
        if stage == "probe":
            if grip >= self.probe.grip and signals["rise_mm"] >= self.probe.rise_mm:
                return "carry"
            return self.probe.on_failure if stroke == planned else "stop"
        if stage == "carry":
            if grip == 0:
                return "stop"
            if grip < self.carry.grip or signals["min_load_n"] < self.carry.min_load_n:
                return self.carry.on_failure
            return "place"
        raise ValueError(f"Unknown feedback stage {stage}")


@dataclass(frozen=True)
class Controller:
    """One immutable geometry selector and its shared feedback logic."""

    geometry: program.Controller
    feedback: Feedback

    @property
    def name(self) -> str:
        """Return a path-safe identity for paired evaluation and resume."""
        return "fb_" + program.digest(self.spec())[:16]

    def spec(self) -> dict:
        """Serialize a complete candidate for the next model turn or export."""
        stages = asdict(self.feedback)
        if self.feedback.twist.offset_mm is None:
            del stages["twist"]["offset_mm"]
        if self.feedback.probe.guard_mm is None:
            del stages["probe"]["guard_mm"]
        return dict(self.geometry.spec(), feedback=stages)


def compile_program(preset: policy.Program, spec: dict, plan: dict) -> Controller:
    """Validate geometry, required guards, numeric ranges and preflight permissions.

    Args:
        preset: Starting V1 grasp program.
        spec: JSON with base, rules and all three feedback stages.
        plan: Validated preflight plan with allowed sensors and actions.

    Returns:
        A finite controller with no arbitrary code, timers or unbounded jumps.

    Raises:
        ValueError: An edit is ambiguous, out of bounds or outside the agreed plan.
    """
    if not isinstance(spec, dict) or set(spec) != {"base", "rules", "feedback"}:
        raise ValueError("Expected base, rules and feedback")
    geometry = program.compile_program(preset, dict(base=spec["base"], rules=spec["rules"]))
    if geometry.base.min_grip or any(rule.action.min_grip for rule in geometry.rules):
        raise ValueError("Use the probe retry instead of min_grip")
    stages = spec["feedback"]
    if not isinstance(stages, dict) or set(stages) != set(LIMITS):
        raise ValueError("Missing or unknown feedback stages")
    for stage, bounds in LIMITS.items():
        rule = stages[stage]
        gate = plan["risks"][stage]
        if not isinstance(rule, dict) or rule.get("on_failure") not in gate["on_failure"]:
            raise ValueError(f"Choose a preflight action for {stage}")
        required = set(bounds) | {"on_failure"}
        if stage == "probe" and "guard_mm" not in rule:
            required.remove("guard_mm")
        if stage == "twist":
            required.add("combine")
            if rule.get("combine") not in ("any", "all"):
                raise ValueError("Twist combine must be any or all")
            if "offset_mm" not in rule:
                required.remove("offset_mm")
            elif "contact_offset" not in gate["signals"]:
                raise ValueError("Preflight did not enable contact_offset")
        if set(rule) != required:
            raise ValueError(f"Invalid {stage} guard, expected {sorted(required)}")
        for key, (low, high) in bounds.items():
            if key in rule and (type(rule[key]) not in (int, float) or not low <= rule[key] <= high):
                raise ValueError(f"{stage}.{key} must be in [{low}, {high}]")
    feedback = Feedback(Twist(**stages["twist"]), Probe(**stages["probe"]), Carry(**stages["carry"]))
    return Controller(geometry, feedback)
