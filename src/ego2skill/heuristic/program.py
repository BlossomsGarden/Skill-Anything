"""Compile bounded JSON edits into a first-match controller over measured geometry."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json

from .policy import Program


FEATURES = {
    "cap_x_m": (0.52, 0.72), "cap_y_m": (-0.22, 0.0), "cap_z_m": (1.1, 1.5),
    "table_z_m": (0.88, 1.04), "height_m": (0.27, 0.43), "radius_m": (0.03, 0.055),
}
BOUNDS = {
    "pinch_start": (-0.65, 0.15), "pinch_sweep": (1.3, 2.25),
    "pinch_squeeze": (0.001, 0.006), "pinch_depth": (0.001, 0.009),
    "support_angle": (0.0, 0.55), "support_height": (0.6, 0.86),
    "support_squeeze": (0.001, 0.006), "prior_weight": (0.0, 0.2),
    "strokes": (4, 7), "stroke_s": (1.6, 2.8),
    "place_x": (-0.10, 0.0), "place_y": (-0.26, -0.15),
    "place_height": (0.016, 0.026), "release_lift": (0.006, 0.02),
    "opening": (0.0, 0.45), "min_grip": (0.0, 1.0),
}
MAX_RULES = 3


def digest(value: dict) -> str:
    """Hash a canonical finite JSON object independently of key order and whitespace."""
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def _number(value: object, key: str, limits: tuple[float, float]) -> float:
    if type(value) not in (int, float) or not limits[0] <= value <= limits[1]:
        raise ValueError(f"{key} must be a number in {limits}")
    return float(value)


def _edit(original: Program, patch: dict) -> Program:
    if not isinstance(patch, dict) or patch.keys() - BOUNDS.keys():
        raise ValueError("Only bounded controller parameters can be edited")
    if "strokes" in patch and type(patch["strokes"]) is not int:
        raise ValueError("strokes must be an integer")
    values = {key: _number(value, key, BOUNDS[key]) for key, value in patch.items()}
    if "strokes" in values:
        values["strokes"] = int(values["strokes"])
    if "stroke_s" in values and round(values["stroke_s"], 3) != values["stroke_s"]:
        raise ValueError("stroke_s must be an integer number of milliseconds")
    opening = values.pop("opening", original.opening)
    min_grip = values.pop("min_grip", original.min_grip)
    return Program(original.name, replace(original.plan, **values), opening, min_grip)


def _diff(original: Program, changed: Program) -> dict:
    before = dict(asdict(original.plan), opening=original.opening, min_grip=original.min_grip)
    after = dict(asdict(changed.plan), opening=changed.opening, min_grip=changed.min_grip)
    return {key: value for key, value in after.items() if value != before[key]}


@dataclass(frozen=True)
class Rule:
    """One depth comparison in metres and its precompiled contact plan."""

    feature: str
    op: str
    value: float
    action: Program


@dataclass(frozen=True)
class Controller:
    """Compiled edits of a preset, shared across all resets in one evaluation."""

    preset: Program
    base: Program
    rules: tuple[Rule, ...]

    @property
    def name(self) -> str:
        """Return a host-owned identifier suitable for trial directory names."""
        if not self.rules and self.base == self.preset:
            return self.preset.name
        return "hl_" + digest(self.spec())[:16]

    def spec(self) -> dict:
        """Return canonical edits relative to the original preset."""
        rules = [dict(feature=r.feature, op=r.op, value=r.value, set=_diff(self.base, r.action))
                 for r in self.rules]
        return dict(base=_diff(self.preset, self.base), rules=rules)

    def select(self, cap_m: list[float], table_z_m: float, radius_m: float
               ) -> tuple[Program, int | None]:
        """Resolve the first matching rule from one measured world-frame depth fit.

        Args:
            cap_m: XYZ position of the cap in metres.
            table_z_m: Tabletop height in metres.
            radius_m: Barrel radius in metres.

        Returns:
            Contact program and zero-based rule index, or None for the default.
        """
        x, y, z = cap_m
        features = dict(cap_x_m=x, cap_y_m=y, cap_z_m=z, table_z_m=table_z_m,
                        height_m=z - table_z_m, radius_m=radius_m)
        for index, rule in enumerate(self.rules):
            actual = features[rule.feature]
            if ((rule.op == ">" and actual > rule.value)
                    or (rule.op == "<" and actual < rule.value)):
                return rule.action, index
        return self.base, None


def compile_program(preset: Program, spec: dict) -> Controller:
    """Validate one complete candidate and precompute every possible action.

    Args:
        preset: Validated V1 controller providing defaults.
        spec: Absolute parameter edits in base and ordered first-match rules.

    Returns:
        An immutable controller with no model-supplied executable expressions.

    Raises:
        ValueError: Unknown fields, invalid comparisons, out-of-range values,
            or a rule that has no effect on the base program.
    """
    if not isinstance(spec, dict) or set(spec) != {"base", "rules"}:
        raise ValueError("Expected exactly base and rules")
    base = _edit(preset, spec["base"])
    if not isinstance(spec["rules"], list) or len(spec["rules"]) > MAX_RULES:
        raise ValueError(f"Expected at most {MAX_RULES} ordered rules")
    rules = []
    for item in spec["rules"]:
        if not isinstance(item, dict) or set(item) != {"feature", "op", "value", "set"}:
            raise ValueError("Expected feature, op, value and set in a rule")
        feature = item["feature"]
        if not isinstance(feature, str) or feature not in FEATURES or item["op"] not in ("<", ">"):
            raise ValueError("Expected a permitted depth feature and < or >")
        value = _number(item["value"], feature, FEATURES[feature])
        action = _edit(base, item["set"])
        if action == base:
            raise ValueError("A rule must change the base controller")
        rules.append(Rule(feature, item["op"], value, action))
    return Controller(preset, base, tuple(rules))
