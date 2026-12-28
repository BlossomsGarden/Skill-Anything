"""Batch numeric intent review of fresh S2 rollouts, never a visual or latch certification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from ego2skill.tools.io import file_hash, read, write
from .s2_design import request
from .s2_review import inspect_trial


def _prepare(trial: Path) -> None:
    if "tips.json" not in read(trial / "evidence.json"):
        inspect_trial(trial)


def _summary(trial: Path) -> dict:
    report = read(trial / "result.json")
    tips = read(trial / "tips.json")
    interactions = report["interactions"]
    return dict(
        support_fraction=interactions["e000:right:0"]["direct_contact_fraction"],
        support_N=report["support_normal_range_n"],
        unsupported=report["unsupported_samples"], bench=report["bench_samples"],
        right_squeeze_fraction=interactions["e000:right:1"]["direct_contact_fraction"],
        squeeze_end=[item["actual"] for item in interactions["e000:right:1"]["goal_checks"]],
        final=[item["actual"] for item in report["goal_checks"][:5]],
        caps={name: [part["cap_loaded_states"], part["first_last_cap_s"], part["peak_cap_n"]]
              for name, part in tips.items()},
        cooperation=all(item["passed"] for item in report["cooperation"]),
    )


def _judge(root: Path, trials: list[Path]) -> None:
    criteria = read(trials[0] / "program.json")["intent_criteria"]
    if any(read(path / "program.json")["intent_criteria"] != criteria for path in trials):
        raise ValueError("Mismatched intent criteria")
    records = {path.parent.name: _summary(path) for path in trials}
    digests = {path.parent.name: file_hash(path / "evidence.json") for path in trials}
    snapshot = dict(criteria=criteria, evidence=digests, records=records)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = root / "input.json"
    if source.exists() and read(source) != snapshot:
        raise ValueError("Changed evidence or batch membership")
    write(source, snapshot)
    prompt = (
        "Independently judge each simulated fold against each frozen criterion in order. "
        "Numeric evidence only, no images. Do not infer latch closure. Physics and exact replay passed. "
        "Right hand must hold continuously, no bench; squeeze phase 0.433-2.1s before left folds "
        "2.5s onward. Initial width .0909 m, braces .419 rad, arms .78 rad. squeeze_end and final "
        "list [width m (.029-.045), left/right braces rad (.08-.20)], final additionally has "
        "left/right arm angles rad (1.85-2.85). Caps = [loaded states,[first,last seconds],peak N] "
        "from direct left-hand contact. Reject shortcuts, absent or ambiguous evidence. "
        "Return JSON object keyed by exact case ID, each value an array of five strings, one per "
        "criterion, formatted 'pass: concise numerical reason' or 'fail: reason' or 'unverified: reason'. "
        f"Criteria: {json.dumps(criteria)}. Cases: {json.dumps(records)}"
    )
    work = root / "judge"
    answer = read(work / "answer.json") if (work / "answer.json").exists() else request(work, prompt)
    if set(answer) != set(records):
        raise ValueError("Expected a decision for every case")
    for trial in trials:
        case = trial.parent.name
        checks = []
        for criterion, line in zip(criteria, answer[case], strict=True):
            status, _, reason = line.partition(":")
            if status not in ("pass", "fail", "unverified") or not reason.strip():
                raise ValueError(f"Invalid review for {case}")
            checks.append(dict(criterion=criterion, verdict=status, reason=reason.strip(),
                               evidence=[str(trial / name) for name in ("program.json", "result.json", "tips.json")]))
        verdict = root / f"{case}.json"
        write(verdict, dict(evidence_sha256=digests[case], reviewer="DeepSeek Harness (numeric only)",
                            intent_checks=checks))
        if any(item["verdict"] == "unverified" for item in checks):
            continue
        if (trial / "review/verdict.json").exists():
            if read(trial / "review/verdict.json") != read(verdict):
                raise ValueError(f"Different existing verdict for {case}")
        else:
            inspect_trial(trial, verdict)


def main() -> None:
    """Prepare per-trial contact evidence, or review a fixed list in independent sessions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    trials = [Path(line).resolve(strict=True) for line in args.list.read_text().splitlines()]
    if not trials or len({path.parent.name for path in trials}) != len(trials):
        raise ValueError("Expected distinct case IDs")
    if args.review is None:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(_prepare, trials))
        return
    valid = [path for path in trials if all(part["cap_loaded_states"] > 0
             for part in read(path / "tips.json").values())]
    for start in range(0, len(valid), 15):
        _judge(args.review / f"group-{start:04d}", valid[start:start + 15])
    passed = [path for path in valid if read(path / "result.json")["task_success"]]
    args.review.mkdir(exist_ok=True, parents=True)
    (args.review / "accepted.txt").write_text("".join(f"{path}\n" for path in passed))
    print(f"Accepted {len(passed)} of {len(trials)}")


if __name__ == "__main__":
    main()
