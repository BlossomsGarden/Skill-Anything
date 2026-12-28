"""Contract checks for pre-authoring task and generalization planning."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from reconstruction_pipeline.task_analysis import generate, prompt, sequence_sheet, validate


def example() -> dict:
    """Build a task-specific plan without depending on a model or simulator."""
    return {
        "schema_version": 1,
        "task_type": "articulated object opening",
        "task_goal": "remove a closure from a container",
        "observed_sequence": ["one hand steadies the container", "the other separates the closure"],
        "evidence": ["the closure is clear of the opening in the final frame"],
        "inferred_success_condition": "the closure completely leaves the opening",
        "uncertainties": ["the hidden thread profile is not visible"],
        "generalization_plan": {
            "task_invariants": ["the closure remains removable through valid contact"],
            "diversity_axes": [
                {
                    "category": "object_geometry",
                    "variable": "neck and closure interface",
                    "variations": ["narrow compatible neck", "wide compatible neck"],
                    "task_relevance": "the interface affects closure contact and removal",
                    "feasibility_check": "check fitted parts and initial retention in the same scene",
                    "success_check": "check complete separation under the permitted action",
                },
                {
                    "category": "initial_state",
                    "variable": "container placement",
                    "variations": ["upright near center", "upright with a lateral offset"],
                    "task_relevance": "the placement changes the approach and support",
                    "feasibility_check": "check reachability and stable support",
                    "success_check": "check complete separation for each placement",
                },
            ],
        },
    }


def bottle_example() -> dict:
    """Extend the generic plan with seven checkable bottle factors."""
    plan = deepcopy(example())
    plan["task_type"] = "bottle cap removal"
    plan["task_goal"] = "remove the cap from the bottle"
    factors = (
        ("placement", "initial_state", "bottle placement",
         ["upright near center", "far_high: X = 0.0225 m on a table raised by 0.06 m"]),
        ("fill_mass", "object_configuration", "bottle fill mass",
         ["near_empty: water_fill_fraction = 0.09", "water_fill_fraction = 0.1"]),
        ("bottle_cap_variant", "object_geometry", "bottle and cap interface",
         ["narrow compatible cap", "wide compatible cap"]),
        ("support_height", "object_geometry", "support height", ["reference table", "raised by 0.06 m"]),
        ("support_color", "appearance", "support color", ["light support", "dark support"]),
        ("support_friction", "mechanism", "support friction", ["higher grip support", "lower grip support"]),
        ("ready_pose", "robot_configuration", "two-hand resting pose",
         ["closer symmetrical palms", "wider symmetrical palms"]),
    )
    template = plan["generalization_plan"]["diversity_axes"][0]
    plan["generalization_plan"]["diversity_axes"] = [
        {
            **template,
            "bottle_factor": factor,
            "category": category,
            "variable": variable,
            "variations": variations,
            "task_relevance": f"{variable} can affect this bottle task",
            "feasibility_check": f"check {variable} preserves a reachable, stable setup",
            "success_check": "check that the cap completely separates from the bottle",
        }
        for factor, category, variable, variations in factors
    ]
    return plan


class TaskAnalysisTest(unittest.TestCase):
    """Check the model output boundary and durable planning artifact."""

    def test_preserves_task_specific_axes(self) -> None:
        plan = example()
        self.assertIs(validate(plan), plan)
        self.assertEqual(len(plan["generalization_plan"]["diversity_axes"]), 2)

    def test_rejects_visual_only_diversity(self) -> None:
        plan = example()
        for axis in plan["generalization_plan"]["diversity_axes"]:
            axis["category"] = "lighting"
        with self.assertRaisesRegex(ValueError, "two distinct task-specific"):
            validate(plan)

    def test_rejects_repeated_category_and_missing_checks(self) -> None:
        plan = example()
        plan["generalization_plan"]["diversity_axes"][1]["category"] = "object_geometry"
        with self.assertRaisesRegex(ValueError, "two distinct task-specific"):
            validate(plan)
        plan = example()
        del plan["generalization_plan"]["diversity_axes"][1]["success_check"]
        with self.assertRaisesRegex(ValueError, "success_check"):
            validate(plan)

    def test_bottle_plan_requires_seven_distinct_factors_with_physical_categories(self) -> None:
        plan = bottle_example()
        axes = plan["generalization_plan"]["diversity_axes"]
        self.assertEqual(
            {axis["bottle_factor"]: axis["category"] for axis in axes},
            {
                "placement": "initial_state",
                "fill_mass": "object_configuration",
                "bottle_cap_variant": "object_geometry",
                "support_height": "object_geometry",
                "support_color": "appearance",
                "support_friction": "mechanism",
                "ready_pose": "robot_configuration",
            },
        )
        for axis in axes:
            with self.subTest(factor=axis["bottle_factor"]):
                self.assertEqual(len(axis["variations"]), 2)
                for field in ("variable", "task_relevance", "feasibility_check", "success_check"):
                    self.assertTrue(axis[field])
        self.assertIs(validate(plan), plan)

    def test_bottle_detection_uses_task_description(self) -> None:
        for field in ("task_type", "task_goal"):
            with self.subTest(field=field):
                plan = bottle_example()
                plan["task_type"] = example()["task_type"]
                plan["task_goal"] = example()["task_goal"]
                plan[field] = "remove a cap from a bottle"
                plan["generalization_plan"]["diversity_axes"].pop()
                with self.assertRaisesRegex(ValueError, "ready_pose"):
                    validate(plan)

    def test_bottle_opening_persists_host_plan_without_launching_collection(self) -> None:
        plan = bottle_example()
        plan["task_type"] = "two-handed manipulation"
        plan["task_goal"] = "separate the closure"
        plan["host_execution"] = {"auto_run": True, "argv": ["untrusted"]}
        agent = Mock()
        agent.ask.return_value = plan
        focus = "Sole success: remove the cap from the bottle"
        scratch = Path.cwd() / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="bottle-plan-") as directory:
            work = Path(directory)
            with patch("subprocess.Popen") as launch:
                result = generate(agent, work, [], focus)
            launch.assert_not_called()
            agent.ask.assert_called_once()
            saved = json.loads((work / "task_analysis.json").read_text())
            self.assertEqual(saved, result)
        self.assertEqual(saved["explicit_run_criteria"], focus)
        contract = saved["host_execution"]
        self.assertEqual(contract["executor"], "host")
        self.assertFalse(contract["auto_run"])
        self.assertIn("independent_bottle_probe", contract["prerequisites"])
        argv = contract["argv"]
        self.assertEqual(argv[:4], ["python", "-m", "ego2skill.sim.bottle_pipeline", "--enriched"])
        self.assertEqual(dict(zip(argv[4::2], argv[5::2], strict=True)), {
            "--video": "{workspace}/source/video.mp4", "--scene-xml": "{workspace}/simulation/scene.xml",
            "--robot-xml": "{robot_xml}", "--phases": "{phases}", "--tracks": "{tracks}",
            "--touch": "{touch}", "--output": "{output}",
        })
        manifest = contract["manifest"]
        self.assertEqual(manifest["path"], "{output}/episodes/manifest.json")
        self.assertEqual(manifest["schema"], "bottle_s2_episodes_v2")
        self.assertEqual(manifest["target"], 100)
        self.assertTrue(manifest["require_complete"])
        self.assertFalse(manifest["training_ready"])
        self.assertEqual(manifest["acceptance_details"], "enrichment")
        self.assertEqual(manifest["required_contract"], "pinch_recovery_v2")
        self.assertEqual(manifest["required_pass"], "enrichment.passed")
        self.assertIn("enrichment.contract", manifest["resume_match"])

    def test_enrichment_requires_contact_evidence_and_accepted_motion_and_coverage(self) -> None:
        contract = validate(bottle_example())["host_execution"]
        audit = contract["physical_audit"]
        self.assertTrue(audit["reference_first"])
        self.assertEqual(audit["replay_hz"], 1000)
        self.assertCountEqual(audit["required_flags"], ["robot_demo_validated", "replay_passed"])
        self.assertCountEqual(audit["required_stages"], [
            "stabilize", "twist", "lift", "carry", "place", "withdraw",
            "bottle_stable", "ready_pose", "head_framing",
        ])
        requirements = contract["enrichment"]
        self.assertEqual(requirements["population"], "accepted")
        self.assertEqual(requirements["minimum_source"], "enrichment.contract.minimum")
        self.assertCountEqual(requirements["report_fields"],
                              ["contract", "counts", "missing", "unique_plans", "passed"])
        self.assertEqual(requirements["on_unmet_target"], "incomplete")
        recovery = requirements["regrasp"]
        self.assertCountEqual(recovery["groups"], ["recovered", "direct"])
        self.assertTrue(recovery["same_episode"])
        self.assertIn("reset_retry", recovery["exclude"])
        self.assertEqual(recovery["channels"], ["right_thumb_cap", "right_index_cap"])
        self.assertEqual(recovery["verify_on_replay"], ["decision", "release", "reacquisition_before_twist"])
        self.assertEqual(recovery["on_failure"], "reject_episode")
        motion = requirements["action_diversity"]
        self.assertEqual(motion["strokes"], [4, 5, 6])
        self.assertEqual(motion["groups"], ["strokes_4", "strokes_5", "strokes_6"])
        self.assertEqual(motion["required_unique_plans"], 100)
        self.assertTrue({"approach_y", "pinch_sweep", "stroke_s", "place_x"} <= set(motion["plan_axes"]))
        self.assertIn("ready_pose_only", motion["exclude"])
        coverage = requirements["hard_joint_coverage"]
        self.assertTrue(coverage["same_episode"])
        self.assertEqual(coverage["far"], {"field": "xy_m[0]", "op": ">=", "value": 0.0225})
        self.assertEqual(coverage["high"], {"field": "table_height_m", "op": ">=", "value": 0.06})
        self.assertEqual(coverage["far_high"], {"all_of": ["far", "high"]})
        self.assertEqual(coverage["near_empty"], {"field": "water_fill_fraction", "op": "<", "value": 0.1})
        self.assertEqual(coverage["grid"]["minimum_per_cell"], 2)
        self.assertEqual(coverage["grid"]["x_edges_m"], [-0.045, -0.0225, 0, 0.0225, 0.045])
        self.assertEqual(coverage["grid"]["table_edges_m"], [0, 0.02, 0.04, 0.06, 0.08])
        self.assertCountEqual(coverage["target_deficits"], ["far_high", "near_empty", "high", "far"])

    def test_chinese_bottle_focus_selects_enriched_collection(self) -> None:
        plan = bottle_example()
        plan.update(task_type="双手操作", task_goal="拧瓶盖", observed_sequence=["左手稳瓶", "右手旋转"])
        self.assertIn("--enriched", validate(plan)["host_execution"]["argv"])

    def test_other_tasks_have_no_bottle_execution(self) -> None:
        other = bottle_example()
        other.update(task_type="bottle transport", task_goal="move a sealed bottle",
                     observed_sequence=["lift the bottle", "place the bottle"])
        for plan in (example(), other):
            with self.subTest(task=plan["task_type"]):
                plan["host_execution"] = {"auto_run": True}
                self.assertNotIn("host_execution", validate(plan))

    def test_reuse_compares_original_copies_before_adding_host_plan(self) -> None:
        import numpy as np

        from reconstruction_pipeline.run import reuse_verified_evidence

        scratch = Path.cwd() / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="bottle-reuse-") as directory:
            previous = Path(directory) / "previous"
            source = previous / "workspace"
            evidence = source / "evidence/vggt"
            evidence.mkdir(parents=True)
            work = Path(directory) / "current/workspace"
            work.mkdir(parents=True)
            video = work / "video.mp4"
            video.write_bytes(b"identical source")
            digest = sha256(video.read_bytes()).hexdigest()
            (previous / "protocol.json").write_text(json.dumps({
                "video_sha256": digest, "frames": 2, "fps": 30,
            }))
            (source / "TASK.txt").write_text("Open the bottle\n")
            (evidence / "report.json").write_text(json.dumps({
                "video_sha256": digest, "status": "complete", "total_video_frames": 2,
                "processed_frames": [0, 1],
            }))
            (evidence / "cameras.json").write_text('{"frames":[{"frame":0},{"frame":1}]}')
            np.savez(evidence / "predictions.npz", frame_ids=[0, 1])
            original = bottle_example()
            (previous / "task_analysis.json").write_text(json.dumps(original))
            copy = source / "task_analysis.json"
            copy.write_text(json.dumps({**original, "host_execution": {"auto_run": True}}))
            with self.assertRaisesRegex(ValueError, "differs from the saved contract"):
                reuse_verified_evidence(previous, work, video, [], 2, 30, "Open the bottle")
            copy.write_text(json.dumps(original))
            result = reuse_verified_evidence(previous, work, video, [], 2, 30, "Open the bottle")
            self.assertEqual(json.loads(copy.read_text()), original)
            self.assertEqual(json.loads((work / "task_analysis.json").read_text()), result)
            self.assertEqual(result["host_execution"], validate(bottle_example())["host_execution"])

    def test_only_legacy_six_factor_opening_plan_gets_host_ready_pose(self) -> None:
        original = bottle_example()
        axes = original["generalization_plan"]["diversity_axes"]
        axes.pop()
        upgraded = validate(original, reuse=True)
        self.assertEqual(len(axes), 6)
        ready = upgraded["generalization_plan"]["diversity_axes"][-1]
        self.assertEqual(ready["source"], "host_legacy_upgrade")
        self.assertEqual(ready["bottle_factor"], "ready_pose")
        self.assertEqual(upgraded["host_execution"], validate(bottle_example())["host_execution"])
        with self.assertRaisesRegex(ValueError, "ready_pose"):
            validate(dict(original, host_execution={}), reuse=True)
        axes.pop(1)
        with self.assertRaisesRegex(ValueError, "fill_mass"):
            validate(original, reuse=True)

    def test_bottle_plan_rejects_missing_and_duplicate_factors(self) -> None:
        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"].pop(1)
        with self.assertRaisesRegex(ValueError, "fill_mass"):
            validate(plan)

        plan = bottle_example()
        del plan["generalization_plan"]["diversity_axes"][1]["bottle_factor"]
        with self.assertRaisesRegex(ValueError, "bottle_factor|fill_mass"):
            validate(plan)

        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"][1]["bottle_factor"] = "placement"
        with self.assertRaisesRegex(ValueError, "placement"):
            validate(plan)

        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"].pop()
        with self.assertRaisesRegex(ValueError, "ready_pose"):
            validate(plan)

    def test_bottle_plan_rejects_visual_categories_for_physical_factors(self) -> None:
        for index in (0, 1, 2, 3, 5, 6):
            for category in ("appearance", "lighting", "camera"):
                plan = bottle_example()
                axis = plan["generalization_plan"]["diversity_axes"][index]
                with self.subTest(factor=axis["bottle_factor"], category=category):
                    axis["category"] = category
                    with self.assertRaisesRegex(ValueError, axis["bottle_factor"]):
                        validate(plan)

    def test_bottle_plan_rejects_wrong_physical_category(self) -> None:
        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"][3]["category"] = "initial_state"
        with self.assertRaisesRegex(ValueError, "support_height"):
            validate(plan)

    def test_support_color_is_appearance_not_background_or_camera(self) -> None:
        for category in ("background", "camera"):
            with self.subTest(category=category):
                plan = bottle_example()
                plan["generalization_plan"]["diversity_axes"][4]["category"] = category
                with self.assertRaisesRegex(ValueError, "support_color"):
                    validate(plan)

    def test_bottle_plan_rejects_insufficient_planning(self) -> None:
        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"] = example()["generalization_plan"]["diversity_axes"]
        with self.assertRaisesRegex(ValueError, "placement"):
            validate(plan)

        plan = bottle_example()
        plan["generalization_plan"]["diversity_axes"][3]["variations"] = ["low support"]
        with self.assertRaisesRegex(ValueError, "variations"):
            validate(plan)

    def test_prompt_describes_bottle_contract_and_uncertain_measurements(self) -> None:
        request = prompt()
        for factor in (
            "placement", "fill_mass", "bottle_cap_variant", "support_height",
            "support_color", "support_friction",
            "ready_pose",
        ):
            with self.subTest(factor=factor):
                self.assertIn(factor, request)
        self.assertIn("bottle_factor", request)
        self.assertIn("bottle", request.lower())
        self.assertIn("physical", request.lower())
        self.assertIn("feasibility_check", request)
        self.assertIn("success_check", request)
        self.assertIn("Do not invent measured dimensions", request)
        self.assertIn("body height and radius", request)
        self.assertIn("cap fit", request)
        self.assertIn("water capacity", request)
        self.assertIn("robot reach", request)
        self.assertIn("OWN episode's starting joint configuration", request)
        self.assertIn("native robot head camera", request)
        self.assertIn("in the same episode", request)
        self.assertIn("joint coverage on accepted episodes", request)
        self.assertIn("ego2skill.sim.bottle_pipeline --enriched", request)

    def test_bottle_prompts_relay_the_active_coverage_contract(self) -> None:
        templates = {"task_analysis": prompt()}
        for name in ("prompt_bottle_core.txt", "prompt_bottle_recovery.txt",
                     "prompt_bottle_3x64.txt", "handoff_prompt.txt"):
            templates[name] = Path(__file__).with_name(name).read_text()
        for name, template in templates.items():
            with self.subTest(template=name):
                self.assertIn("host_execution", template)
                self.assertIn("ego2skill.sim.bottle_pipeline --enriched", template)
                self.assertIn("manifest['enrichment']", template)
                self.assertIn("4/5/6 twist strokes", template)
                self.assertIn("far_high", template)
                self.assertIn("xy_m[0] >= 0.0225 m and table_height_m >= 0.06 m in the same episode", template)
                self.assertIn("near_empty", template)
                self.assertIn("water_fill_fraction < 0.1", template)

    def test_explicit_bottle_criteria_reject_incomplete_plan_without_writing(self) -> None:
        class Agent:
            def ask(self, request: str, images: list[Path]) -> dict:
                return example()

        temporary_root = Path(os.environ.get("TMPDIR", Path.cwd() / "tmp"))
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            workspace = Path(directory)
            with self.assertRaisesRegex(ValueError, "Bottle task requires planned bottle_factor"):
                generate(Agent(), workspace, [], "Sole success: remove the cap from the bottle")
            self.assertFalse((workspace / "task_analysis.json").exists())

    def test_explicit_run_criteria_reach_agent_and_artifact(self) -> None:
        class Agent:
            def ask(self, request: str, images: list[Path]) -> dict:
                self.request = request
                self.images = images
                answer = example()
                answer["inferred_success_condition"] = "the closure is placed elsewhere"
                return answer

        agent = Agent()
        temporary_root = Path(os.environ.get("TMPDIR", Path.cwd() / "tmp"))
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            workspace = Path(directory)
            images = [workspace / "first.jpg", workspace / "sequence.jpg"]
            result = generate(agent, workspace, images, "Sole success: closure separates")
            self.assertEqual(agent.images, images)
            self.assertIn("Sole success: closure separates", agent.request)
            self.assertEqual(json.loads((workspace / "task_analysis.json").read_text()), result)
            self.assertEqual(result["explicit_run_criteria"], "Sole success: closure separates")
            self.assertEqual(result["acceptance_source"], "explicit_run_criteria")
            self.assertEqual(result["inferred_success_condition"], "the closure is placed elsewhere")
        self.assertIn("do not add secondary actions", prompt("Sole success: closure separates"))

    def test_sequence_sheet_retains_source_clock_and_image(self) -> None:
        import cv2
        import numpy as np

        temporary_root = Path(os.environ.get("TMPDIR", Path.cwd() / "tmp"))
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            source = Path(directory) / "source.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 36))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(531):
                    writer.write(np.full((36, 64, 3), index % 256, dtype=np.uint8))
            finally:
                writer.release()

            capture = cv2.VideoCapture(str(source))

            class SequentialCapture:
                def __getattr__(self, name: str):
                    return getattr(capture, name)

                def set(self, *args: object) -> None:
                    raise AssertionError("Random seeking is not reliable for this video")

            with patch("cv2.VideoCapture", return_value=SequentialCapture()):
                sheet = sequence_sheet(source, Path(directory) / "sequence.jpg")
            self.assertEqual(len(sheet["sampled_frames"]), 16)
            self.assertEqual(sheet["sampled_frames"][0], 0)
            self.assertEqual(sheet["sampled_frames"][-1], 530)
            self.assertTrue(Path(sheet["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
