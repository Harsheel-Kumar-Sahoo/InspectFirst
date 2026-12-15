"""Job: check the saved val and test prediction files against the source files.
Imports: sys, src modules. Exports: nothing (exit code 1 if anything fails)."""
import sys

from src import config, data_io, predictors, submission


def valid_labels():
    labels = set(config.CLASS_CODES)
    for split in ("train", "val"):
        labels |= set(predictors.load_inspection_split(split)[config.CLASS_TARGET].dropna())
    return labels


def report(name, path, check):
    problems = check(path) if path.exists() else ["file not found"]
    print(f"{'PASS' if not problems else 'FAIL'}  {name}")
    for problem in problems:
        print(f"      {problem}")
    return not problems


def main():
    labels = valid_labels()
    passed = []
    for split in ("val", "test"):
        folder = config.PREDICTION_DIR / split
        feeders = data_io.load_feeders(split)
        inspections = data_io.load_inspections(split)
        passed.append(report(
            f"{split} feeders", folder / config.FEEDER_PREDICTION_FILE,
            lambda path: submission.validate_feeders(path, feeders),
        ))
        passed.append(report(
            f"{split} inspections", folder / config.INSPECTION_PREDICTION_FILE,
            lambda path: submission.validate_inspections(path, inspections, labels),
        ))
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()