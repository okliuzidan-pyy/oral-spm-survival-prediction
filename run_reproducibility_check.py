#!/usr/bin/env python3
"""Run the complete locked development/validation workflow and verify it."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent


def require_inputs() -> None:
    data_dir = Path(os.environ.get("ORAL_SPM_DATA_DIR", PACKAGE_ROOT / "private_analysis_data"))
    paths = [
        Path(os.environ.get("ORAL_SPM_DEVELOPMENT_FILE", data_dir / "development.csv")),
        Path(
            os.environ.get(
                "ORAL_SPM_TEMPORAL_FILE", data_dir / "temporal_validation.csv"
            )
        ),
        Path(
            os.environ.get(
                "ORAL_SPM_EXTERNAL_FILE", data_dir / "external_validation.csv"
            )
        ),
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing private analysis-ready inputs: " + "; ".join(missing))


def run(script: str) -> None:
    subprocess.run(
        [sys.executable, str(PACKAGE_ROOT / "code" / script)],
        cwd=PACKAGE_ROOT,
        env=os.environ.copy(),
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-nested-cv", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()
    require_inputs()
    if not args.skip_nested_cv:
        run("01_nested_candidate_models.py")
    if not args.skip_validation:
        run("02_fit_validate_locked_model.py")
    if args.skip_nested_cv or args.skip_validation:
        print("Partial run completed. Full reference verification was not requested.")
    else:
        run("03_verify_reproduced_results.py")


if __name__ == "__main__":
    main()
