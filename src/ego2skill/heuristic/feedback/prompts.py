"""Provide the model with causal stage observations and separate replay outcomes."""

from dataclasses import asdict
import json

from .. import policy, program
from .program import LIMITS


def traces(trials: list[dict]) -> list[dict]:
    """Summarize development decisions, omitting hidden reset parameters.

    Args:
        trials: Reviewed trials of one candidate in scene order.

    Returns:
        Per-scene observations and labels including reset and planning failures.
    """
    evidence = []
    for row in trials:
        item = dict(index=row["index"], strict=row["robot_demo_validated"], rule=row.get("rule"),
                    failures=row["failure_reasons"])
        if "measurement" in row:
            fit = row["measurement"]
            item["geometry_mm"] = [round(v * 1000) for v in
                                   (*fit["cap_m"], fit["table_z_m"], fit["radius_m"])]
        stages = row.get("supervision", {})
        for event in row.get("feedback", {}).get("events", []):
            stage = event["stage"]
            signals = event["signals"]
            events = item.setdefault(stage, [])
            label = stages[stage][len(events)]
            observation = [event["action"], round(signals["grip"], 2),
                           round(signals["slip_mm_s"], 1), round(signals["min_load_n"], 2)]
            if stage == "twist":
                observation.extend([round(signals["dx_mm"], 1), round(signals["dy_mm"], 1),
                                    round(label["gain_rad"], 2)])
            elif stage == "probe":
                observation.extend([round(signals["rise_mm"], 1), label["clear"], label["held"]])
            else:
                observation.append(label["held"])
            events.append(observation)
        evidence.append(item)
    return evidence


def proposal(preset: policy.Program, plan: dict, history: list[dict], best: dict | None) -> str:
    """Ask for complete feedback programs subject to the preflight decisions.

    Args:
        preset: Initial contact parameters, in metres, radians and seconds.
        plan: Validated model-authored risk plan.
        history: Completed development rounds with supervision metrics.
        best: Incumbent development result or None on the first turn.

    Returns:
        Text for the SDK or an external model. No evaluation seed or traces
        enter the request.
    """
    bounds = {key: value for key, value in program.BOUNDS.items() if key != "min_grip"}
    recent = []
    for summary in history[-3:]:
        options = [{key: item[key] for key in ("program", "scores", "passed", "metrics")}
                   for item in summary["evaluated"]]
        recent.append(dict(rejected=summary["rejected"], evaluated=options))
    incumbent = None
    if best:
        failures = [item for item in best["traces"] if not item["strict"]]
        successes = [item for item in best["traces"] if item["strict"]]
        incumbent = dict(program=best["program"], scores=best["scores"], metrics=best["metrics"],
                         traces=failures[:16] + successes[:5])
    payload = dict(preset=asdict(preset), preflight=plan, bounds=bounds, features_m=program.FEATURES,
                   feedback_bounds=LIMITS, incumbent=incumbent, recent=recent)
    return (
        "Design lightweight S2 bottle-opening programs. Aim for at least 90% strict completion "
        "on varied scenes. Optimize strict passes first, then complete actions, lifts and twists. "
        "Return JSON only: {\"hypothesis\":\"physical reason for edits\",\"candidates\":[...]} with "
        "one to three distinct complete programs. Each is {\"base\":{},\"rules\":[],\"feedback\":{...}}. "
        "Base overrides preset values in bounds (metres, radians, seconds; strokes integer, "
        "stroke_s in whole ms). Up to three first-match depth rules, e.g. "
        "{\"feature\":\"cap_x_m\",\"op\":\">\",\"value\":0.64,\"set\":{\"stroke_s\":2.55}}. "
        "Use < or >. height_m=cap_z_m-table_z_m. No reset-specific edits. "
        "Write all three stages inside feedback. Each needs a single on_failure action string "
        "from preflight.risks[stage].on_failure. Add these exact fields within feedback_bounds: "
        "twist {grip,slip_mm_s,combine,on_failure,optional offset_mm}; "
        "probe {grip,rise_mm,on_failure,optional guard_mm}; "
        "carry {grip,min_load_n,on_failure}. At each forward sweep end, combine='any' or 'all' "
        "tests high tangential speed OR/AND (low grip fraction OR excessive median contact "
        "midpoint offset). Only enable offset_mm with contact_offset. A response slows, tightens "
        "or counters measured drift on the next motion. The last sweep leads to a 48 mm lift. "
        "Require 200 ms of sufficient loaded contact elevation and grip before lateral travel. "
        "A low but confirmed loaded rise can precede finger-table collision. Optional probe "
        "guard_mm raises the later placement by guard_mm minus observed rise, clipped to 0-4 mm. "
        "Retry lowers and retwists once, opening before descent when unloaded. The carry gate "
        "tests grip fraction and P10 weak pad load before descent. Slow requires a fresh 200 ms "
        "check and stops on repeated failure. No grip halts transport. Grip is the fraction of samples with "
        "both pads >=0.1 N. Slowing lengthens motion by up to 20%. "
        "Development calibration: successful twists often show 5-12 mm/s, distressed grasps "
        "can exceed 15 mm/s. Lifted loaded contacts typically rise 37-42 mm. Far or high "
        "grasps can drift laterally near wrist limits. Retain a preset-geometry control in "
        "the first batch. In later batches revise feedback logic and use regressions. "
        "geometry_mm is [x,y,z,table_z,radius]. Each event starts [action,grip,slip_mm_s,min_load_n]. "
        "Twist appends [dx_mm,dy_mm,replayed_gain_rad], probe appends [rise_mm,clear,held], "
        "carry appends [held]. Replay labels are offline only. Twist alarm confusion uses "
        "relative rotation below 65% of commanded sweep as a proxy. Probe checks 200 ms "
        "of positive clearance by the decision. Avoid repeating previous programs.\n"
        + json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
