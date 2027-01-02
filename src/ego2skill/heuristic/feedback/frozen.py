"""Bind a supervised controller to its demonstration, assets and execution code."""

from concurrent.futures import Executor
from pathlib import Path

from ego2skill.tools.io import dump, file_hash, read

from .. import bottle
from ..program import digest
from . import control, experiment, motion, program, review, sensing, supervision


SCHEMA = "s2_heuristic_v3"


def hashes() -> dict[str, str]:
    """Fingerprint the existing paired evaluation and all V3 execution modules."""
    versions = bottle.evaluation_hashes()
    for module in (control, motion, experiment, program, review, sensing, supervision):
        versions[module.__name__] = file_hash(module.__file__)
    versions[__name__] = file_hash(__file__)
    return versions


def export(initial: dict, inputs: dict, plan: dict, best: dict, history: list[dict]) -> dict:
    """Seal the development winner and preflight contract before reset sampling."""
    record = dict(schema=SCHEMA, initial=initial, inputs=inputs, plan=plan, program=best["program"],
                  evaluation_sha256=hashes(), development_seed=initial["development_seed"],
                  development=dict(round=best["round"], scores=best["scores"],
                                   history_sha256=digest({"rounds": history})))
    return dict(record, policy_sha256=digest(record))


def restore(record: dict, inputs: dict, seed: int) -> program.Controller:
    """Check provenance and compile a single program for an independent evaluation.

    Args:
        record: Full V3 policy including the original V1 export.
        inputs: Freshly computed asset and controller fingerprints including meshes.
        seed: Evaluation reset seed, disjoint from the development seed.

    Raises:
        ValueError: Program, plan, implementation, asset or seed mismatch.
    """
    payload = {key: value for key, value in record.items() if key != "policy_sha256"}
    if (record.get("schema") != SCHEMA or record.get("policy_sha256") != digest(payload)
            or record.get("evaluation_sha256") != hashes() or record.get("inputs") != inputs
            or "robot_meshes_sha256" not in inputs):
        raise ValueError("Modified feedback policy, assets or evaluation implementation")
    original = record["initial"]
    if record["development_seed"] != original["development_seed"] or seed == record["development_seed"]:
        raise ValueError("Evaluation requires a different seed from development")
    source = {key: value for key, value in inputs.items() if key != "robot_meshes_sha256"}
    preset = bottle.preset(original, source)
    plan = supervision.validate_plan(record["plan"])
    return program.compile_program(preset, record["program"], plan)


def evaluate_frozen(path: Path, robot_xml: Path, scene_xml: Path, output: Path, *, seed: int,
                    trials: int, workers: int, executor: Executor | None = None) -> dict:
    """Run the frozen feedback policy with the standard bottle pipeline arguments.

    Args:
        path: V3 policy JSON containing both source hand priors.
        robot_xml: Fixed S2 asset with 58 drives.
        scene_xml: Nominal bottle asset.
        output: Fresh output directory for the manifest and audited trajectories.
        seed: Independent reset seed.
        trials: Number of attempted scenes, including failed resets.
        workers: CPU simulation concurrency.
        executor: Caller-owned worker pool, if supplied.

    Returns:
        Stage counts and detector metrics for exactly one frozen policy.
    """
    record = read(path)
    config = bottle.prepare_export(record["initial"], robot_xml, scene_xml, output,
                                   seed=seed, trials=trials, workers=workers)
    controller = restore(record, bottle.fingerprints(config, learned=True), seed)
    rows, scores = experiment.evaluate_batch(config, (controller,), executor)
    dump(output / "policy.json", record)
    manifest = output / "manifest.json"
    metrics = review.metrics(rows)
    dump(manifest, dict(seed=seed, trials=rows, scores=scores, metrics=metrics,
                        policy_sha256=file_hash(output / "policy.json")))
    result = dict(complete=True, training_ready=False, search=False, seed=seed, selected=controller.name,
                  scores=scores, metrics=metrics, manifest_sha256=file_hash(manifest))
    dump(output / "result.json", result)
    return result
