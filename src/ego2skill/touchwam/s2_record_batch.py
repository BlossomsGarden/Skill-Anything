"""Record an ordered list of reviewed S2 trials with shared rendering resources."""

import argparse
from pathlib import Path
from time import perf_counter

from .s2_record import Recorder


def _trials(list_file: Path) -> list[Path]:
    """Read absolute trial directories in their requested recording order.

    Raises:
        ValueError: The list is empty, contains a blank or relative path, or
            repeats a trial directory.
    """
    lines = list_file.read_text().splitlines()
    if not lines:
        raise ValueError("Expected at least one absolute trial path")
    trials = []
    seen = set()
    for number, line in enumerate(lines, start=1):
        name = line.strip()
        if not name or not Path(name).is_absolute():
            raise ValueError(f"Expected an absolute trial path on line {number}")
        trial = Path(name).resolve(strict=True)
        if not trial.is_dir() or trial in seen:
            raise ValueError(f"Missing or repeated trial directory on line {number}: {trial}")
        seen.add(trial)
        trials.append(trial)
    return trials


def main() -> None:
    """Record accepted trials into consecutive, exclusive HDF5 case files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", required=True, type=Path, dest="list_file")
    parser.add_argument("--sensor-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    trials = _trials(args.list_file)
    targets = [args.output / f"case-{number:04d}.hdf5"
               for number in range(1, len(trials) + 1)]
    existing = next((target for target in targets if target.exists()), None)
    if existing is not None:
        raise FileExistsError(existing)
    args.output.mkdir(parents=True, exist_ok=True)
    with Recorder(args.sensor_dir) as recorder:
        for number, (trial, target) in enumerate(zip(trials, targets, strict=True), start=1):
            started = perf_counter()
            recorder.record(trial, target)
            print(f"{number}/{len(trials)} {target} {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
