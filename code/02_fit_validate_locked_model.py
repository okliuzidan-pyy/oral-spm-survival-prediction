#!/usr/bin/env python3
"""Fit the locked ridge Cox model and reproduce temporal/external validation.

The ridge penalty, predictor domains, transformations, and validation cohorts are
locked before this script is run. Validation cohorts are not used for fitting,
standardization, coefficient estimation, baseline survival, or risk cut points.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import lifelines
import numpy as np
import pandas as pd
import scipy
import sklearn
import sksurv
import statsmodels
import statsmodels.api as sm
import xgboost
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

import model_common as common


PENALIZER = 0.01
BOOTSTRAPS = int(os.environ.get("ORAL_SPM_BOOTSTRAPS", "500"))
TABLES = common.ROOT / "validation" / "tables"
MODEL = common.ROOT / "validation" / "model"
AUDIT = common.ROOT / "audit"
for folder in (TABLES, MODEL, AUDIT):
    folder.mkdir(parents=True, exist_ok=True)


def survival_predictions(model, x: pd.DataFrame):
    risk = model.predict_partial_hazard(x).to_numpy(float)
    survival_h = model.predict_survival_function(x, times=common.HORIZONS).T.to_numpy(float)
    survival_grid = model.predict_survival_function(x, times=common.GRID).T.to_numpy(float)
    return risk, survival_h, survival_grid


def fit_locked_model(dev, temporal, external):
    x_dev = common.matrix(dev, common.FULL_CATS)
    x_temporal = common.matrix(temporal, common.FULL_CATS, x_dev.columns.tolist())
    x_external = common.matrix(external, common.FULL_CATS, x_dev.columns.tolist())
    z_dev, z_temporal, metadata = common._standardize(x_dev, x_temporal)
    z_external = common.apply_standardization(x_external, metadata)

    frame = z_dev.copy()
    frame["time"] = dev.OS_time_model.to_numpy(float)
    frame["event"] = dev.OS_event.to_numpy(int)
    model = CoxPHFitter(penalizer=PENALIZER).fit(frame, "time", "event")
    return (
        model,
        metadata,
        survival_predictions(model, z_dev),
        survival_predictions(model, z_temporal),
        survival_predictions(model, z_external),
    )


def bootstrap_metrics(train, test, predictions, cohort, seed):
    risk, survival_h, survival_grid = predictions
    point = common.metrics(train, test, risk, survival_h, survival_grid)
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(1, BOOTSTRAPS + 1):
        index = rng.integers(0, len(test), len(test))
        sample = test.iloc[index].reset_index(drop=True)
        try:
            result = common.metrics(
                train,
                sample,
                risk[index],
                survival_h[index],
                survival_grid[index],
            )
            rows.append({"replicate": replicate, **result})
        except Exception:
            continue
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / f"{cohort}_metric_bootstrap.csv", index=False)
    intervals = []
    for metric, estimate in point.items():
        values = raw[metric].dropna()
        intervals.append(
            {
                "cohort": cohort,
                "metric": metric,
                "estimate": estimate,
                "CI_lower": values.quantile(0.025),
                "CI_upper": values.quantile(0.975),
                "bootstrap_successes": len(values),
            }
        )
    return point, pd.DataFrame(intervals)


def ipcw_binary(train, test, horizon):
    censoring = KaplanMeierFitter().fit(train.OS_time_model, 1 - train.OS_event)
    time = test.OS_time_model.to_numpy(float)
    event = test.OS_event.to_numpy(int)
    case = (event == 1) & (time <= horizon)
    control = time > horizon
    known = case | control
    y = case[known].astype(int)
    known_time = time[known]
    is_case = y.astype(bool)
    weights = np.empty(known.sum(), dtype=float)
    weights[is_case] = 1.0 / np.maximum(
        censoring.predict(known_time[is_case]).to_numpy(float), 1e-6
    )
    weights[~is_case] = 1.0 / max(float(censoring.predict(horizon)), 1e-6)
    return known, y, weights


def calibration_point(train, test, predicted_survival, horizon):
    known, outcome, weights = ipcw_binary(train, test, horizon)
    survival = np.clip(predicted_survival[known], 1e-6, 1 - 1e-6)
    complementary_loglog = np.log(-np.log(survival))
    family = sm.families.Binomial(link=sm.families.links.CLogLog())
    citl = sm.GLM(
        outcome,
        np.ones((len(outcome), 1)),
        family=family,
        freq_weights=weights,
        offset=complementary_loglog,
    ).fit()
    slope = sm.GLM(
        outcome,
        sm.add_constant(complementary_loglog),
        family=family,
        freq_weights=weights,
    ).fit()
    km = KaplanMeierFitter().fit(test.OS_time_model, test.OS_event)
    observed_risk = 1.0 - float(km.predict(horizon))
    predicted_risk = float(np.mean(1.0 - predicted_survival))
    return {
        "horizon_months": int(horizon),
        "n_known": int(known.sum()),
        "calibration_in_the_large": float(citl.params[0]),
        "calibration_slope": float(slope.params[1]),
        "recalibration_intercept": float(slope.params[0]),
        "observed_KM_risk": observed_risk,
        "mean_predicted_risk": predicted_risk,
        "observed_to_predicted_risk_ratio": observed_risk / predicted_risk,
    }


def calibration_bootstrap(train, test, survival_h, cohort, seed):
    point = [
        calibration_point(train, test, survival_h[:, index], horizon)
        for index, horizon in enumerate(common.HORIZONS)
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(1, BOOTSTRAPS + 1):
        index = rng.integers(0, len(test), len(test))
        sample = test.iloc[index].reset_index(drop=True)
        for column, horizon in enumerate(common.HORIZONS):
            try:
                rows.append(
                    {
                        "replicate": replicate,
                        **calibration_point(
                            train, sample, survival_h[index, column], horizon
                        ),
                    }
                )
            except Exception:
                continue
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / f"{cohort}_calibration_bootstrap.csv", index=False)
    metrics = [
        "calibration_in_the_large",
        "calibration_slope",
        "recalibration_intercept",
        "observed_KM_risk",
        "mean_predicted_risk",
        "observed_to_predicted_risk_ratio",
    ]
    output = []
    for item in point:
        subset = raw.loc[raw.horizon_months.eq(item["horizon_months"])]
        row = {"cohort": cohort, **item, "bootstrap_successes": subset.replicate.nunique()}
        for metric in metrics:
            row[f"{metric}_CI_lower"] = subset[metric].quantile(0.025)
            row[f"{metric}_CI_upper"] = subset[metric].quantile(0.975)
        output.append(row)
    return pd.DataFrame(output)


def grouped_calibration(test, survival_h, cohort, groups):
    rows = []
    for column, horizon in enumerate(common.HORIZONS):
        data = test[["OS_time_model", "OS_event"]].reset_index(drop=True).copy()
        data["predicted_survival"] = survival_h[:, column]
        data["group"] = pd.qcut(data.predicted_survival, groups, duplicates="drop")
        for group_index, (_, subset) in enumerate(data.groupby("group", observed=True), 1):
            km = KaplanMeierFitter().fit(subset.OS_time_model, subset.OS_event)
            interval = km.confidence_interval_survival_function_
            position = int(interval.index.searchsorted(horizon, side="right") - 1)
            lower, upper = (1.0, 1.0) if position < 0 else map(float, interval.iloc[position, [0, 1]])
            rows.append(
                {
                    "cohort": cohort,
                    "horizon_months": int(horizon),
                    "group": group_index,
                    "n": len(subset),
                    "mean_predicted_survival": float(subset.predicted_survival.mean()),
                    "observed_KM_survival": float(km.predict(horizon)),
                    "KM_95CI_lower": lower,
                    "KM_95CI_upper": upper,
                }
            )
    return pd.DataFrame(rows)


def followup_support(data, cohort):
    reverse_km = KaplanMeierFitter().fit(data.OS_time_model, 1 - data.OS_event)
    rows = []
    for horizon in common.HORIZONS:
        rows.append(
            {
                "cohort": cohort,
                "horizon_months": int(horizon),
                "n_total": len(data),
                "number_at_risk": int((data.OS_time_model >= horizon).sum()),
                "deaths_by_horizon": int(
                    ((data.OS_event == 1) & (data.OS_time_model <= horizon)).sum()
                ),
                "censored_before_horizon": int(
                    ((data.OS_event == 0) & (data.OS_time_model < horizon)).sum()
                ),
                "total_deaths": int(data.OS_event.sum()),
                "total_censored": int((data.OS_event == 0).sum()),
                "reverse_KM_median_followup_months": float(reverse_km.median_survival_time_),
            }
        )
    return pd.DataFrame(rows)


def dca_source(train, test, survival_h, cohort):
    rows = []
    for column, horizon in enumerate(common.HORIZONS):
        known, outcome, weights = ipcw_binary(train, test, horizon)
        predicted_risk = 1.0 - survival_h[known, column]
        n = len(test)
        prevalence = float(np.sum(weights * outcome) / n)
        for threshold in np.arange(0.05, 0.61, 0.01):
            positive = predicted_risk >= threshold
            true_positive = float(np.sum(weights * outcome * positive) / n)
            false_positive = float(np.sum(weights * (1 - outcome) * positive) / n)
            rows.extend(
                [
                    {
                        "cohort": cohort,
                        "horizon_months": int(horizon),
                        "threshold": threshold,
                        "strategy": "10-domain ridge Cox",
                        "net_benefit": true_positive
                        - false_positive * threshold / (1 - threshold),
                    },
                    {
                        "cohort": cohort,
                        "horizon_months": int(horizon),
                        "threshold": threshold,
                        "strategy": "Evaluate all",
                        "net_benefit": prevalence
                        - (1 - prevalence) * threshold / (1 - threshold),
                    },
                    {
                        "cohort": cohort,
                        "horizon_months": int(horizon),
                        "threshold": threshold,
                        "strategy": "Evaluate none",
                        "net_benefit": 0.0,
                    },
                ]
            )
    return pd.DataFrame(rows)


def risk_stratification(dev_risk, cohorts):
    cutpoints = np.quantile(dev_risk, [1 / 3, 2 / 3])
    labels = ["Low", "Intermediate", "High"]
    rows = []
    for cohort, data, risk in cohorts:
        groups = pd.cut(
            risk,
            [-np.inf, cutpoints[0], cutpoints[1], np.inf],
            labels=labels,
            include_lowest=True,
        )
        frame = pd.DataFrame(
            {
                "risk_group": groups,
                "OS_time": data.OS_time_model.to_numpy(float),
                "OS_event": data.OS_event.to_numpy(int),
            }
        )
        test = multivariate_logrank_test(frame.OS_time, frame.risk_group, frame.OS_event)
        for label in labels:
            subset = frame.loc[frame.risk_group.eq(label)]
            km = KaplanMeierFitter().fit(subset.OS_time, subset.OS_event)
            row = {
                "cohort": cohort,
                "risk_group": label,
                "n": len(subset),
                "deaths": int(subset.OS_event.sum()),
                "median_OS_months": float(km.median_survival_time_),
                "global_logrank_p": float(test.p_value),
            }
            for horizon in common.HORIZONS:
                row[f"OS_{int(horizon)}m"] = float(km.predict(horizon))
            rows.append(row)
    return cutpoints, pd.DataFrame(rows)


def main() -> None:
    dev, temporal, external = common.load_cohorts(strict_counts=True)
    common.save_data_audit(dev, temporal, external)
    model, metadata, dev_prediction, temporal_prediction, external_prediction = fit_locked_model(
        dev, temporal, external
    )

    temporal_point, temporal_ci = bootstrap_metrics(
        dev, temporal, temporal_prediction, "Temporal_validation", common.SEED + 3101
    )
    external_point, external_ci = bootstrap_metrics(
        dev, external, external_prediction, "External_validation", common.SEED + 3102
    )
    pd.concat([temporal_ci, external_ci], ignore_index=True).to_csv(
        TABLES / "validation_performance_with_95CI.csv", index=False
    )

    calibration = pd.concat(
        [
            calibration_bootstrap(
                dev, temporal, temporal_prediction[1], "Temporal_validation", common.SEED + 3103
            ),
            calibration_bootstrap(
                dev, external, external_prediction[1], "External_validation", common.SEED + 3104
            ),
        ],
        ignore_index=True,
    )
    calibration.to_csv(TABLES / "calibration_with_95CI.csv", index=False)
    pd.concat(
        [
            grouped_calibration(temporal, temporal_prediction[1], "Temporal_validation", 10),
            grouped_calibration(external, external_prediction[1], "External_validation", 3),
        ],
        ignore_index=True,
    ).to_csv(TABLES / "calibration_plot_points.csv", index=False)
    pd.concat(
        [
            followup_support(temporal, "Temporal_validation"),
            followup_support(external, "External_validation"),
        ],
        ignore_index=True,
    ).to_csv(TABLES / "followup_and_horizon_support.csv", index=False)
    pd.concat(
        [
            dca_source(dev, temporal, temporal_prediction[1], "Temporal_validation"),
            dca_source(dev, external, external_prediction[1], "External_validation"),
        ],
        ignore_index=True,
    ).to_csv(TABLES / "exploratory_DCA_source_data.csv", index=False)

    cutpoints, risk_table = risk_stratification(
        dev_prediction[0],
        [
            ("Development", dev, dev_prediction[0]),
            ("Temporal_validation", temporal, temporal_prediction[0]),
            ("External_validation", external, external_prediction[0]),
        ],
    )
    risk_table.to_csv(TABLES / "risk_stratification.csv", index=False)

    coefficients = model.summary.reset_index().rename(columns={"covariate": "term"})
    coefficients.to_csv(MODEL / "locked_ridge_coefficients.csv", index=False)
    baseline = model.baseline_survival_.reset_index()
    baseline.columns = ["time_months", "baseline_survival"]
    baseline.to_csv(MODEL / "baseline_survival.csv", index=False)

    predictions = []
    for cohort, data, values in [
        ("Development", dev, dev_prediction),
        ("Temporal_validation", temporal, temporal_prediction),
        ("External_validation", external, external_prediction),
    ]:
        risk, survival_h, _ = values
        predictions.append(
            pd.DataFrame(
                {
                    "cohort": cohort,
                    "analysis_row": np.arange(1, len(data) + 1),
                    "risk_score": risk,
                    "predicted_OS_12m": survival_h[:, 0],
                    "predicted_OS_36m": survival_h[:, 1],
                    "predicted_OS_60m": survival_h[:, 2],
                }
            )
        )
    pd.concat(predictions, ignore_index=True).to_csv(
        MODEL / "predictions_without_source_identifiers.csv", index=False
    )

    specification = {
        "model": "Locked 10-domain ridge Cox",
        "ridge_penalizer": PENALIZER,
        "seed": common.SEED,
        "prediction_horizons_months": common.HORIZONS.tolist(),
        "feature_columns": metadata.keep,
        "coefficients": model.params_.to_dict(),
        "continuous_columns": metadata.continuous,
        "pre_Cox_standardization_mean": dict(
            zip(metadata.continuous, map(float, metadata.scaler.mean_))
        ),
        "pre_Cox_standardization_scale": dict(
            zip(metadata.continuous, map(float, metadata.scaler.scale_))
        ),
        "lifelines_Cox_centering_mean": model._norm_mean.to_dict(),
        "risk_cutpoints": list(map(float, cutpoints)),
        "development_n": len(dev),
        "development_events": int(dev.OS_event.sum()),
        "temporal_n": len(temporal),
        "temporal_events": int(temporal.OS_event.sum()),
        "external_n": len(external),
        "external_events": int(external.OS_event.sum()),
        "temporal_performance": temporal_point,
        "external_performance": external_point,
        "validation_cohorts_used_for_selection_or_fitting": False,
    }
    (MODEL / "locked_10domain_ridge_Cox_model.json").write_text(
        json.dumps(specification, indent=2), encoding="utf-8"
    )
    versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "lifelines": lifelines.__version__,
        "scikit-survival": sksurv.__version__,
        "xgboost": xgboost.__version__,
        "statsmodels": statsmodels.__version__,
        "bootstrap_replicates": BOOTSTRAPS,
    }
    (AUDIT / "environment_versions.json").write_text(
        json.dumps(versions, indent=2), encoding="utf-8"
    )
    print(json.dumps(specification, indent=2))


if __name__ == "__main__":
    main()
