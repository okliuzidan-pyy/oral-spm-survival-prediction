#!/usr/bin/env python3
"""Verify regenerated aggregate results against the locked references."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("ORAL_SPM_OUTPUT_DIR", PACKAGE_ROOT / "outputs"))
REFERENCE = PACKAGE_ROOT / "reference_results"
ATOL = float(os.environ.get("ORAL_SPM_VERIFY_ATOL", "1e-10"))


def fail(message: str) -> None:
    raise AssertionError(message)


def compare_number(label: str, actual: float, expected: float) -> float:
    difference = abs(float(actual) - float(expected))
    if not np.isfinite(difference) or difference > ATOL:
        fail(
            f"{label}: expected {expected:.16g}, observed {actual:.16g}, "
            f"absolute difference {difference:.3g} exceeds {ATOL:.3g}"
        )
    return difference


def verify_candidate_models() -> dict:
    reference = pd.read_csv(REFERENCE / "candidate_models_nested_cv.csv")
    actual_path = OUTPUT_ROOT / "nested_cv/candidate_model_comparison.csv"
    actual = pd.read_csv(actual_path)
    if "delta_mean_Harrell_C_vs_ridge" not in actual:
        ridge = float(
            actual.loc[actual.model.eq("Ridge clinical Cox"), "mean_Harrell_C"].iloc[0]
        )
        actual["delta_mean_Harrell_C_vs_ridge"] = actual.mean_Harrell_C - ridge
    reference = reference.set_index("model").sort_index()
    actual = actual.set_index("model").sort_index()
    if reference.index.tolist() != actual.index.tolist():
        fail("Candidate-model names differ from the locked reference")
    maximum = 0.0
    for column in reference.select_dtypes(include=[np.number]).columns:
        for model in reference.index:
            maximum = max(
                maximum,
                compare_number(
                    f"candidate/{model}/{column}",
                    actual.loc[model, column],
                    reference.loc[model, column],
                ),
            )
    spec = json.loads(
        (OUTPUT_ROOT / "nested_cv/locked_selection_specification.json").read_text(
            encoding="utf-8"
        )
    )
    if spec["selected_model"] != "Ridge clinical Cox":
        fail(f"Unexpected selected model: {spec['selected_model']}")
    return {
        "status": "PASS",
        "models": len(reference),
        "maximum_absolute_difference": maximum,
        "selected_model": spec["selected_model"],
    }


def normalized_cohort(value: str) -> str:
    return str(value).replace("_10domain", "")


def verify_validation() -> dict:
    reference = pd.read_csv(REFERENCE / "validation_performance.csv")
    actual = pd.read_csv(
        OUTPUT_ROOT / "validation/tables/validation_performance_with_95CI.csv"
    )
    reference["cohort"] = reference.cohort.map(normalized_cohort)
    actual["cohort"] = actual.cohort.map(normalized_cohort)
    keys = ["cohort", "metric"]
    reference = reference.sort_values(keys).reset_index(drop=True)
    actual = actual.sort_values(keys).reset_index(drop=True)
    if not reference[keys].equals(actual[keys]):
        fail("Validation cohort/metric rows differ from the locked reference")
    maximum = 0.0
    for column in ["estimate", "CI_lower", "CI_upper"]:
        for index in range(len(reference)):
            label = f"validation/{reference.loc[index, 'cohort']}/{reference.loc[index, 'metric']}/{column}"
            maximum = max(
                maximum,
                compare_number(label, actual.loc[index, column], reference.loc[index, column]),
            )
    if not np.array_equal(
        actual.bootstrap_successes.to_numpy(), reference.bootstrap_successes.to_numpy()
    ):
        fail("Bootstrap-success counts differ from the locked reference")
    return {
        "status": "PASS",
        "metric_rows": len(reference),
        "maximum_absolute_difference": maximum,
    }


def compare_mapping(label: str, actual: dict, expected: dict) -> float:
    if set(actual) != set(expected):
        fail(f"{label}: keys differ")
    maximum = 0.0
    for key in expected:
        maximum = max(
            maximum,
            compare_number(f"{label}/{key}", actual[key], expected[key]),
        )
    return maximum


def verify_locked_model() -> dict:
    expected = json.loads(
        (PACKAGE_ROOT / "model/locked_10domain_ridge_Cox_model.json").read_text(
            encoding="utf-8"
        )
    )
    actual = json.loads(
        (OUTPUT_ROOT / "validation/model/locked_10domain_ridge_Cox_model.json").read_text(
            encoding="utf-8"
        )
    )
    if actual["feature_columns"] != expected["feature_columns"]:
        fail("Locked feature columns differ")
    maximum = compare_mapping("coefficients", actual["coefficients"], expected["coefficients"])
    maximum = max(
        maximum,
        compare_mapping(
            "standardization_mean",
            actual["pre_Cox_standardization_mean"],
            expected["standardization_mean"],
        ),
        compare_mapping(
            "standardization_scale",
            actual["pre_Cox_standardization_scale"],
            expected["standardization_scale"],
        ),
    )
    for index, value in enumerate(expected["risk_cutpoints"]):
        maximum = max(
            maximum,
            compare_number(
                f"risk_cutpoint/{index}", actual["risk_cutpoints"][index], value
            ),
        )
    for cohort in ["temporal", "external"]:
        maximum = max(
            maximum,
            compare_mapping(
                f"{cohort}_performance",
                actual[f"{cohort}_performance"],
                expected[f"{cohort}_performance"],
            ),
        )
    for key in [
        "ridge_penalizer",
        "seed",
        "development_n",
        "development_events",
        "temporal_n",
        "temporal_events",
        "external_n",
        "external_events",
    ]:
        maximum = max(maximum, compare_number(key, actual[key], expected[key]))

    expected_baseline = pd.read_csv(PACKAGE_ROOT / "model/baseline_survival.csv")
    actual_baseline = pd.read_csv(OUTPUT_ROOT / "validation/model/baseline_survival.csv")
    if expected_baseline.shape != actual_baseline.shape:
        fail("Baseline-survival table shape differs")
    baseline_difference = float(
        np.max(np.abs(expected_baseline.to_numpy(float) - actual_baseline.to_numpy(float)))
    )
    if baseline_difference > ATOL:
        fail(
            f"Baseline survival maximum absolute difference {baseline_difference:.3g} "
            f"exceeds {ATOL:.3g}"
        )
    maximum = max(maximum, baseline_difference)
    return {
        "status": "PASS",
        "encoded_coefficients": len(expected["coefficients"]),
        "maximum_absolute_difference": maximum,
    }


def main() -> None:
    results = {
        "candidate_models": verify_candidate_models(),
        "validation": verify_validation(),
        "locked_model": verify_locked_model(),
        "absolute_tolerance": ATOL,
        "overall_status": "PASS",
    }
    audit = OUTPUT_ROOT / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    (audit / "reproducibility_verification.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
