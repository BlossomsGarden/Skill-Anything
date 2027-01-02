"""Exercise causal event validation, replay labels and post-retry counts."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from .. import policy
from . import review
from .program import Carry, Feedback, Probe, Twist


def _event(stage: str, stroke: int, first: int, stop: int, action: str) -> dict:
    signals = dict(grip=1.0, slip_mm_s=0.5, dx_mm=-1.0, dy_mm=0.0, rise_mm=5.0, min_load_n=1.0)
    return dict(stage=stage, stroke=stroke, first_ms=first, stop_ms=stop, signals=signals, action=action)


class ReviewTest(unittest.TestCase):
    """Use independent synthetic replay channels and scripted rule responses."""

    def setUp(self) -> None:
        """Set up a failed probe followed by one more turn and a successful probe."""
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="feedback-review-")
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "audit.npz"
        preset = policy.programs()[0]
        self.program = replace(preset, plan=replace(preset.plan, strokes=2, pinch_sweep=2.0))
        self.events = [
            _event("twist", 1, 10, 110, "slow"),
            _event("twist", 2, 120, 220, "continue"),
            _event("probe", 2, 220, 450, "retry"),
            _event("twist", 3, 460, 560, "tighten"),
            _event("probe", 3, 560, 810, "carry"),
            _event("carry", 3, 810, 900, "place"),
        ]
        yaw = np.zeros(901)
        yaw[[109, 110, 219, 559]] = [0.2, 2.0, 1.3, 1.5]
        clearance = np.zeros(901)
        clearance[251:451] = 0.005
        clearance[580:810] = 0.01
        loads = np.ones((901, 3))
        loads[809, 2] = 0
        self.audit = dict(time_ms=np.arange(901), relative_cap_yaw_rad=yaw, clearance_m=clearance,
                          contact_names=["right_index_cap", "left_bottle", "right_thumb_cap"],
                          contact_normal_force_n=loads)
        self._write_audit()
        self.rules = Mock(spec=Feedback)
        self.rules.probe = Probe(20.0, 0.95, "retry")

    def _write_audit(self, last_ms: int = 900) -> None:
        """Keep the independent replay clock aligned with an early terminal action."""
        audit = dict(self.audit, time_ms=np.arange(last_ms + 1))
        for name in ("relative_cap_yaw_rad", "clearance_m", "contact_normal_force_n"):
            audit[name] = self.audit[name][:last_ms + 1]
        np.savez(self.path, **audit)

    def _check(self, events: list[dict], *, retry: bool = True,
               decisions: list[str] | None = None) -> dict:
        self.rules.decide.side_effect = (decisions if decisions is not None
                                         else [event["action"] for event in events])
        feedback = dict(events=events, turn_ms=10, extra_turn=retry)
        return review.check(self.path, feedback, self.program, self.rules)

    def test_exclusive_stops_and_independent_contact_evidence(self) -> None:
        """Ignore samples at the decision boundary and distinguish hold from clearance."""
        result = self._check(self.events)
        self.assertEqual(self.rules.decide.call_count, 6)
        self.rules.decide.assert_any_call("twist", self.events[3]["signals"], 3, 2)
        first, second, third = result["twist"]
        self.assertEqual(first["gain_rad"], 0.2)
        self.assertEqual(first["delay_ms"], 100)
        self.assertFalse(second["undertransfer"])
        self.assertTrue(third["alarm"])
        self.assertIsNone(third["delay_ms"])
        initial, final = result["probe"]
        self.assertEqual(initial["clear_ms"], 199)
        self.assertFalse(initial["clear"])
        self.assertTrue(initial["held"])
        self.assertTrue(final["clear"])
        self.assertFalse(final["held"])
        self.assertEqual(final["delay_ms"], 30)
        self.assertTrue(result["carry"][0]["held"])
        json.dumps(result, allow_nan=False)

    def test_real_rules_recheck_signals_and_retry_limit(self) -> None:
        """Use the frozen guards and check the exact 200 ms clearance boundary."""
        rules = Feedback(Twist(1.0, 0.9, "any", "slow"), Probe(20.0, 0.95, "retry"),
                         Carry(0.5, 0.95, "stop"))
        self.events[0]["signals"]["slip_mm_s"] = 1.0
        self.events[3]["action"] = "continue"
        self.events[4]["signals"]["rise_mm"] = 20.0
        self.audit["clearance_m"][609] = 0.0
        self._write_audit()
        feedback = dict(events=self.events, turn_ms=10, extra_turn=True)
        result = review.check(self.path, feedback, self.program, rules)
        self.assertEqual(result["probe"][1]["delay_ms"], 0)
        self.events[4]["signals"]["rise_mm"] = 19.9
        with self.assertRaisesRegex(ValueError, "probe"):
            review.check(self.path, feedback, self.program, rules)
        self.events[4]["action"] = "stop"
        self.events.pop()
        self._write_audit(810)
        stopped = review.check(self.path, feedback, self.program, rules)
        self.assertEqual(stopped["carry"], [])
        counts = review.metrics([dict(supervision=stopped, robot_demo_validated=False)])
        self.assertEqual((counts["retries"], counts["retry_confirmed"], counts["retry_strict"]), (1, 0, 0))

    def test_confusion_and_retry_outcomes(self) -> None:
        """Count missed and false detections even when the controller stops early."""
        retry = self._check(self.events)
        self.audit["clearance_m"][250] = 0.01
        self.audit["relative_cap_yaw_rad"][219] = 0.5
        self._write_audit(450)
        stopped = self._check([*self.events[:2], dict(self.events[2], action="stop")], retry=False)
        self.assertTrue(stopped["probe"][0]["clear"])
        self.assertEqual(stopped["carry"], [])
        self.audit["clearance_m"][400] = 0
        self._write_audit(480)
        premature = self._check([*self.events[:2], dict(self.events[2], action="carry"),
                                 _event("carry", 2, 450, 480, "stop")], retry=False)
        rows = [dict(supervision=retry, robot_demo_validated=True), dict(supervision=stopped),
                dict(supervision=premature), dict(robot_demo_validated=True)]
        scores = review.metrics(rows)
        self.assertEqual(scores["trials"], 3)
        self.assertEqual((scores["retries"], scores["retry_confirmed"], scores["retry_strict"]), (1, 1, 1))
        for stage, expected in (("twist", [3, 1, 1, 2]), ("probe", [1, 1, 1, 1])):
            self.assertEqual([scores[stage][key] for key in ("tp", "fp", "tn", "fn")], expected)
        self.assertEqual(scores["probe"]["trigger_rate"], 0.5)
        self.assertEqual(scores["probe"]["mean_delay_ms"], 30)
        self.assertEqual(scores["twist"]["delay_count"], 3)
        self.assertIsNone(review.metrics([{}])["probe"]["trigger_rate"])
        json.dumps(scores, allow_nan=False)

    def test_stop_must_end_at_the_last_replayed_command(self) -> None:
        """Reject a claimed terminal action when the replay continues afterward."""
        probe_stop = [*self.events[:4], dict(self.events[4], action="stop")]
        with self.assertRaises(ValueError):
            self._check(probe_stop)
        self._write_audit(810)
        self.assertEqual(self._check(probe_stop)["carry"], [])

        carry_stop = [*self.events[:-1], dict(self.events[-1], action="stop")]
        self._write_audit()
        self.assertEqual(self._check(carry_stop)["carry"][0]["action"], "stop")
        early_carry_stop = [*self.events[:-1], dict(self.events[-1], stop_ms=899, action="stop")]
        with self.assertRaises(ValueError):
            self._check(early_carry_stop)

    def test_carry_slow_requires_a_200ms_recheck(self) -> None:
        """Accept placement only after a complete second carry observation."""
        prefix = [*self.events[:4], _event("probe", 3, 560, 610, "carry"),
                  _event("carry", 3, 610, 650, "slow")]
        placed = [*prefix, _event("carry", 3, 650, 850, "place")]
        result = self._check(placed)
        self.assertEqual([event["action"] for event in result["carry"]], ["slow", "place"])
        self.assertEqual(self.rules.decide.call_count, len(placed))
        self.rules.decide.assert_any_call("carry", placed[-1]["signals"], 3, 2)

        for events in (prefix, [*prefix, _event("carry", 3, 650, 849, "place")],
                       [*prefix, _event("carry", 3, 650, 850, "slow")]):
            with self.subTest(events=events[-1]), self.assertRaises(ValueError):
                self._check(events)

    def test_rechecked_carry_must_stop_if_still_slow(self) -> None:
        """A second weak hold stops at the replay end, including the forced-stop case."""
        prefix = [*self.events[:4], _event("probe", 3, 560, 610, "carry"),
                  _event("carry", 3, 610, 650, "slow")]
        stopped = [*prefix, _event("carry", 3, 650, 850, "stop")]
        self._write_audit(850)
        forced = [event["action"] for event in prefix] + ["slow"]
        result = self._check(stopped, decisions=forced)
        self.assertEqual([event["action"] for event in result["carry"]], ["slow", "stop"])
        self.assertEqual(self._check(stopped)["carry"][-1]["action"], "stop")

        with self.assertRaises(ValueError):
            self._check(stopped, decisions=[*forced[:-1], "place"])
        placed = [*prefix, dict(stopped[-1], action="place")]
        with self.assertRaises(ValueError):
            self._check(placed, decisions=forced)

        self._write_audit(650)
        premature_stop = [*prefix[:-1], dict(prefix[-1], action="stop")]
        with self.assertRaises(ValueError):
            self._check(premature_stop, decisions=[event["action"] for event in prefix])
        self._write_audit()
        with self.assertRaises(ValueError):
            self._check(stopped, decisions=forced)

    def test_incomplete_duplicate_or_out_of_order_events(self) -> None:
        """Reject missing decisions, excess retries and carry without a positive probe."""
        events = self.events
        cases = [
            [], events[1:], events[:-1], events[:3], events[:2] + events[3:],
            events[:3] + events[5:], events + events[-1:], events[:1] + events,
            events[:4] + [dict(events[4], action="retry")],
            events[:2] + [dict(events[2], action="stop"), _event("carry", 2, 450, 500, "slow")],
        ]
        for index, case in enumerate(cases):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self._check(case, retry=len(case) > 4)
        with self.assertRaisesRegex(ValueError, "extra_turn"):
            self._check(events, retry=False)

    def test_invalid_clocks_observations_and_decisions(self) -> None:
        """Validate event data before allowing a matching scripted action."""
        first = self.events[0]
        for patch in (dict(first_ms=9), dict(stop_ms=121), dict(stop_ms=10), dict(stop_ms=110.0),
                      dict(stroke=True), dict(action="place"), dict(signals={}),
                      dict(signals=dict(first["signals"], grip=True)),
                      dict(signals=dict(first["signals"], slip_mm_s=float("nan")))):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self._check([dict(first, **patch), *self.events[1:]])
        with self.assertRaisesRegex(ValueError, "window"):
            self._check([*self.events[:-1], dict(self.events[-1], stop_ms=901)])
        self.rules.decide.return_value = "continue"
        self.rules.decide.side_effect = None
        with self.assertRaisesRegex(ValueError, "Action"):
            review.check(self.path, dict(events=self.events), self.program, self.rules)

    def test_bad_replay_is_not_a_detection_error(self) -> None:
        """Require aligned finite replay signals and unambiguous finger labels."""
        for patch in (dict(time_ms=np.arange(901) + 1), dict(clearance_m=np.zeros(900)),
                      dict(contact_names=["right_index_cap", "right_index_cap", "right_thumb_cap"]),
                      dict(relative_cap_yaw_rad=np.full(901, np.inf))):
            with self.subTest(channel=list(patch)), self.assertRaises(ValueError):
                np.savez(self.path, **dict(self.audit, **patch))
                self._check(self.events)
