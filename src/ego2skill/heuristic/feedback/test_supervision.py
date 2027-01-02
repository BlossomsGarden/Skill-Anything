"""Preflight planning and stage-gate regression tests for bottle feedback."""

import json
import unittest

from .supervision import contract, planning_prompt, validate_plan


def _answer() -> dict:
    return {"risks": {
        "twist": {
            "mechanism": "A loaded finger can slide across the cap instead of turning it.",
            "signals": ["sustained_load", "tangential_motion"],
            "on_failure": ["tighten", "slow"],
            "audit": ["low_rotation_transfer"],
        },
        "probe": {
            "mechanism": "Engaged threads can block a loaded rise.",
            "signals": ["sustained_load", "contact_rise"],
            "on_failure": ["retry", "stop"],
            "audit": ["clearance", "two_pad_cap_contact"],
        },
        "carry": {
            "mechanism": "Losing one pad's load can precede a drop.",
            "signals": ["sustained_load"],
            "on_failure": ["slow", "stop"],
            "audit": ["two_pad_cap_contact"],
        },
    }}


class SupervisionTest(unittest.TestCase):
    """Exercise the boundary between independent planning and host enforcement."""

    def test_prompt_uses_source_and_revision_errors_without_supplying_stage_answers(self) -> None:
        source = dict(source_grasp_seconds=[4, 9.07], source_regrasps=[[176, 184]], scores=[1])
        first = json.loads(planning_prompt(source, []).splitlines()[-1])
        self.assertEqual(first["sequence"], ["twist", "probe", "carry", "place"])
        self.assertEqual(first["source"]["source_regrasps"], [[176, 184]])
        self.assertEqual(first["source"]["source_grasp_seconds"], [4, 9.07])
        self.assertNotIn("scores", first["source"])
        self.assertNotIn("stages", first)
        self.assertIn("midpoint", first["on_failure"]["recenter"])
        self.assertIn("once", first["on_failure"]["retry"])
        answer = _answer()
        del answer["risks"]["probe"]
        with self.assertRaisesRegex(ValueError, "unconfirmed_detachment") as error:
            validate_plan(answer)
        errors = [str(error.exception)]
        revised = json.loads(planning_prompt(source, errors).splitlines()[-1])
        self.assertEqual(revised, dict(first, errors=errors, revision_constraints=contract()["stages"]))

    def test_phase_annotations_and_missing_evidence(self) -> None:
        source = {"phases": [{"name": "cap_grasp_and_unscrewing", "seconds": [4, 9]}]}
        self.assertEqual(json.loads(planning_prompt(source, []).splitlines()[-1])["source"], source)
        with self.assertRaises(ValueError):
            planning_prompt({"frames": 531}, [])

    def test_contract_and_validated_plan_are_detached(self) -> None:
        host = contract()
        self.assertTrue(host["unknown_is_failure"])
        self.assertEqual(host["stages"]["probe"]["on_pass"], "carry")
        self.assertEqual({stage: gate["on_failure"] for stage, gate in host["stages"].items()}, {
            "twist": ["tighten", "slow", "recenter"],
            "probe": ["retry", "stop"],
            "carry": ["slow", "stop"],
        })
        host["stages"]["probe"]["on_failure"].append("carry")
        self.assertNotIn("carry", contract()["stages"]["probe"]["on_failure"])
        original = _answer()
        validated = validate_plan(original)
        original["risks"]["probe"]["signals"].clear()
        self.assertEqual(validated, _answer())
        self.assertEqual(validate_plan(validated), validated)

    def test_every_stage_and_its_evidence_are_required(self) -> None:
        for stage, entry in _answer()["risks"].items():
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, stage):
                answer = _answer()
                del answer["risks"][stage]
                validate_plan(answer)
            for field in ("signals", "audit"):
                for item in entry[field]:
                    with self.subTest(stage=stage, item=item), self.assertRaisesRegex(ValueError, field):
                        answer = _answer()
                        answer["risks"][stage][field].remove(item)
                        validate_plan(answer)

    def test_recenter_needs_observed_midpoint(self) -> None:
        answer = _answer()
        twist = answer["risks"]["twist"]
        twist["on_failure"] = ["recenter"]
        with self.assertRaisesRegex(ValueError, "contact_offset"):
            validate_plan(answer)
        twist["signals"].append("contact_offset")
        self.assertEqual(validate_plan(answer), answer)

    def test_reject_unsafe_transitions_unobservable_signals_and_malformed_entries(self) -> None:
        for stage, field, value in [
            ("twist", "signals", ["sustained_load", "tangential_motion", "contact_rise"]),
            ("twist", "signals", ["sustained_load", "tangential_motion", "low_rotation_transfer"]),
            ("twist", "on_failure", ["extra_stroke"]),
            ("probe", "signals", ["sustained_load", "contact_rise", "contact_offset"]),
            ("probe", "signals", ["sustained_load", "contact_rise", "clearance"]),
            ("probe", "on_failure", ["carry"]),
            ("probe", "on_pass", "place"),
            ("carry", "on_failure", ["tighten"]),
            ("carry", "signals", ["sustained_load", "two_pad_cap_contact"]),
            ("carry", "mechanism", "  "),
            ("carry", "audit", [["two_pad_cap_contact"]]),
            ("carry", "on_failure", "stop"),
            ("carry", "on_failure", ["slow", "slow"]),
            ("carry", "on_failure", []),
        ]:
            with self.subTest(stage=stage, field=field, value=value), self.assertRaises(ValueError):
                answer = _answer()
                answer["risks"][stage][field] = value
                validate_plan(answer)

    def test_feedback_command_extends_v2_with_an_isolated_output(self) -> None:
        from reconstruction_pipeline.task_analysis import bottle_host_execution

        learning = bottle_host_execution()["heuristic_learning"]
        feedback = learning["feedback"]
        self.assertEqual(feedback["before_development"], contract())
        self.assertTrue(feedback["validated_plan"].endswith("planning/contract.json"))
        command = feedback["learn_argv"].copy()
        command.remove("--feedback")
        self.assertEqual(command, [*learning["learn_argv"][:-1], "{output}/feedback"])
        self.assertEqual(learning["learn_argv"][-1], "{output}/learning")
        for key in ("frozen_policy", "paired_evaluation"):
            self.assertEqual(feedback[key], learning[key].replace("/learning/", "/feedback/"))
