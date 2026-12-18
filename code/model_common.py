#!/usr/bin/env python3
"""Shared utilities for development and validation of the oral-SPM OS model.

This module starts from three de-identified, analysis-ready cohort files. It does
not read raw SEER exports, hospital workbooks, identifiers, or free text.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import (
    brier_score,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv
import xgboost as xgb


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ORAL_SPM_DATA_DIR", PACKAGE_ROOT / "private_analysis_data"))
ROOT = Path(os.environ.get("ORAL_SPM_OUTPUT_DIR", PACKAGE_ROOT / "outputs"))
DEV_FILE = Path(os.environ.get("ORAL_SPM_DEVELOPMENT_FILE", DATA_DIR / "development.csv"))
TEMP_FILE = Path(
    os.environ.get("ORAL_SPM_TEMPORAL_FILE", DATA_DIR / "temporal_validation.csv")
)
EXT_FILE = Path(os.environ.get("ORAL_SPM_EXTERNAL_FILE", DATA_DIR / "external_validation.csv"))

SEED = 20260813
HORIZONS = np.array([12.0, 36.0, 60.0])
GRID = np.arange(6.0, 61.0, 3.0)

CONTINUOUS_SOURCE = ["SPM_age", "Latency_months"]
OUTCOME_SOURCE = ["OS_time", "OS_event"]
FULL_CATS = [
    "Sex",
    "Race_model",
    "Marital_model",
    "Primary_site_group",
    "Primary_stage_recode",
    "SPM_site_model",
    "SPM_grade_group",
    "SPM_stage_recode",
]
LEVELS = {
    "Sex": ["Male", "Female"],
    "Race_model": ["White", "Black", "Asian or Pacific Islander", "Other/Unknown"],
    "Marital_model": ["Married", "Single", "Other"],
    "Primary_site_group": ["Tongue", "Floor of Mouth", "Gum/other mouth", "Lip"],
    "Primary_stage_recode": ["Localized", "Regional", "Distant", "Unknown"],
    "SPM_site_model": [
        "Head and neck",
        "Lung and respiratory system",
        "Prostate",
        "Other digestive system",
        "Urinary tract and kidney",
        "Skin",
        "Esophagus",
        "Breast",
        "Other/rare solid tumor",
    ],
    "SPM_grade_group": [
        "Well differentiated / low grade",
        "Moderately differentiated / intermediate grade",
        "Poorly differentiated / high grade",
        "Undifferentiated / anaplastic",
        "Other / unknown",
    ],
    "SPM_stage_recode": ["Localized", "Regional", "Distant", "Unknown"],
}
MODEL_INTERNAL = [
    "Ridge clinical Cox",
    "Elastic-net Cox",
    "Random survival forest",
    "XGBoost survival-AFT",
]
EXPECTED = {
    "development": (4485, 3818),
    "temporal_validation": (3264, 2186),
    "external_validation": (62, 34),
}


def _prepare_analysis_ready(data: pd.DataFrame, cohort: str) -> pd.DataFrame:
    data = data.copy()
    if "OS_time" not in data and "OS_time_model" in data:
        data["OS_time"] = data["OS_time_model"]
    required = CONTINUOUS_SOURCE + OUTCOME_SOURCE + FULL_CATS
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"{cohort}: missing required columns: {missing}")

    for column in CONTINUOUS_SOURCE + OUTCOME_SOURCE:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[CONTINUOUS_SOURCE + OUTCOME_SOURCE].isna().any().any():
        bad = data[CONTINUOUS_SOURCE + OUTCOME_SOURCE].isna().sum()
        raise ValueError(f"{cohort}: missing numeric values:\n{bad[bad.gt(0)]}")
    if not data["OS_event"].isin([0, 1]).all():
        raise ValueError(f"{cohort}: OS_event must contain only 0 and 1")
    if (data["Latency_months"] < 0).any():
        raise ValueError(f"{cohort}: Latency_months must be non-negative")

    for variable, allowed in LEVELS.items():
        values = data[variable].astype(str)
        invalid = sorted(set(values) - set(allowed))
        if invalid:
            raise ValueError(f"{cohort}: invalid {variable} values: {invalid}")

    data["OS_time_model"] = data["OS_time"].clip(lower=0.5)
    data["Age10"] = (data["SPM_age"] - 65.0) / 10.0
    data["Log2Latency"] = np.log2(data["Latency_months"] + 1.0)
    return data.reset_index(drop=True)


def load_cohorts(strict_counts: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    files = {
        "development": DEV_FILE,
        "temporal_validation": TEMP_FILE,
        "external_validation": EXT_FILE,
    }
    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {name} cohort: {path}. See data_templates/README.md."
            )
    cohorts = {
        name: _prepare_analysis_ready(pd.read_csv(path, low_memory=False), name)
        for name, path in files.items()
    }
    if strict_counts:
        for name, data in cohorts.items():
            expected_n, expected_events = EXPECTED[name]
            observed = (len(data), int(data.OS_event.sum()))
            if observed != (expected_n, expected_events):
                raise ValueError(
                    f"{name}: expected n/events={expected_n}/{expected_events}, "
                    f"observed {observed[0]}/{observed[1]}"
                )
    return (
        cohorts["development"],
        cohorts["temporal_validation"],
        cohorts["external_validation"],
    )


def matrix(data: pd.DataFrame, cats: list[str], columns: list[str] | None = None) -> pd.DataFrame:
    parts = [data[["Age10", "Log2Latency"]].astype(float).reset_index(drop=True)]
    for variable in cats:
        encoded = pd.get_dummies(
            pd.Categorical(data[variable], categories=LEVELS[variable]),
            prefix=variable,
            drop_first=True,
            dtype=float,
        )
        encoded.index = parts[0].index
        parts.append(encoded)
    output = pd.concat(parts, axis=1)
    if columns is not None:
        output = output.reindex(columns=columns, fill_value=0.0)
    return output.astype(float)


def ys(data: pd.DataFrame, truncate: float | None = None) -> np.ndarray:
    time = data.OS_time_model.to_numpy(float).copy()
    event = data.OS_event.to_numpy(int).astype(bool).copy()
    if truncate is not None:
        event = event & (time <= truncate)
        time = np.minimum(time, truncate + 1e-3)
    return Surv.from_arrays(event=event, time=time)


def harrell(data: pd.DataFrame, risk: np.ndarray) -> float:
    return float(concordance_index(data.OS_time_model, -np.asarray(risk).ravel(), data.OS_event))


def _step_eval(functions, times: np.ndarray) -> np.ndarray:
    return np.asarray([[float(function(t)) for t in times] for function in functions])


def _standardize(x_train: pd.DataFrame, x_test: pd.DataFrame):
    keep = x_train.columns[x_train.nunique(dropna=False) > 1].tolist()
    train = x_train.loc[:, keep].reset_index(drop=True).copy()
    test = x_test.reindex(columns=keep, fill_value=0.0).reset_index(drop=True).copy()
    continuous = [column for column in ["Age10", "Log2Latency"] if column in keep]
    scaler = StandardScaler().fit(train[continuous])
    train.loc[:, continuous] = scaler.transform(train[continuous])
    test.loc[:, continuous] = scaler.transform(test[continuous])
    metadata = SimpleNamespace(keep=keep, continuous=continuous, scaler=scaler)
    return train, test, metadata


def apply_standardization(x: pd.DataFrame, metadata) -> pd.DataFrame:
    output = x.reindex(columns=metadata.keep, fill_value=0.0).reset_index(drop=True).copy()
    output.loc[:, metadata.continuous] = metadata.scaler.transform(output[metadata.continuous])
    return output


def _llframe(x: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    frame = x.reset_index(drop=True).copy()
    frame["time"] = data.OS_time_model.to_numpy(float)
    frame["event"] = data.OS_event.to_numpy(int)
    return frame


def fit_predict(name, train, test, x_train, x_test, parameter, seed):
    keep = x_train.columns[x_train.nunique(dropna=False) > 1].tolist()
    raw_train = x_train.loc[:, keep].reset_index(drop=True).copy()
    raw_test = x_test.reindex(columns=keep, fill_value=0.0).reset_index(drop=True).copy()
    standardized_train, standardized_test, metadata = _standardize(raw_train, raw_test)

    if name == "Ridge clinical Cox":
        penalizer = float(parameter)
        model = CoxPHFitter(penalizer=penalizer).fit(
            _llframe(standardized_train, train), "time", "event"
        )
        risk = model.predict_partial_hazard(standardized_test).to_numpy(float)
        survival_h = model.predict_survival_function(standardized_test, times=HORIZONS).T.to_numpy(float)
        survival_grid = model.predict_survival_function(standardized_test, times=GRID).T.to_numpy(float)
    elif name == "Elastic-net Cox":
        model = CoxnetSurvivalAnalysis(
            l1_ratio=0.95,
            alphas=[float(parameter)],
            max_iter=100000,
            fit_baseline_model=True,
        ).fit(standardized_train, ys(train))
        risk = model.predict(standardized_test)
        survival_h = _step_eval(model.predict_survival_function(standardized_test), HORIZONS)
        survival_grid = _step_eval(model.predict_survival_function(standardized_test), GRID)
    elif name == "Random survival forest":
        leaf, max_features = parameter
        model = RandomSurvivalForest(
            n_estimators=350,
            min_samples_split=20,
            min_samples_leaf=int(leaf),
            max_features=max_features,
            n_jobs=-1,
            random_state=seed,
        ).fit(raw_train, ys(train))
        risk = model.predict(raw_test)
        survival_h = _step_eval(model.predict_survival_function(raw_test), HORIZONS)
        survival_grid = _step_eval(model.predict_survival_function(raw_test), GRID)
        metadata.keep = keep
    elif name == "XGBoost survival-AFT":
        depth, eta, rounds, scale = parameter
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": float(scale),
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "max_depth": int(depth),
            "eta": float(eta),
            "seed": int(seed),
            "nthread": -1,
        }
        matrix_train = xgb.DMatrix(raw_train)
        observed = train.OS_time_model.to_numpy(float)
        matrix_train.set_float_info("label_lower_bound", observed)
        matrix_train.set_float_info(
            "label_upper_bound",
            np.where(train.OS_event.to_numpy(int) == 1, observed, np.inf),
        )
        model = xgb.train(params, matrix_train, num_boost_round=int(rounds), verbose_eval=False)
        margin = model.predict(xgb.DMatrix(raw_test), output_margin=True)
        risk = -margin
        survival_h = np.column_stack(
            [1.0 - norm.cdf((np.log(t) - margin) / float(scale)) for t in HORIZONS]
        )
        survival_grid = np.column_stack(
            [1.0 - norm.cdf((np.log(t) - margin) / float(scale)) for t in GRID]
        )
        metadata.keep = keep
    else:
        raise ValueError(name)
    return np.asarray(risk), np.asarray(survival_h), np.asarray(survival_grid), model, metadata


def metrics(train, test, risk, survival_h, survival_grid) -> dict[str, float]:
    y_train = ys(train)
    y_test = ys(test, truncate=60.0)
    auc, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk, HORIZONS)
    uno = concordance_index_ipcw(y_train, y_test, risk, tau=60.0)[0]
    _, brier = brier_score(y_train, y_test, survival_h, HORIZONS)
    output = {
        "Harrell_C": harrell(test, risk),
        "Uno_C_60m": float(uno),
        "Mean_dynamic_AUC": float(mean_auc),
        "IBS_6_60m": float(integrated_brier_score(y_train, y_test, survival_grid, GRID)),
    }
    for index, horizon in enumerate(HORIZONS.astype(int)):
        output[f"AUC_{horizon}m"] = float(auc[index])
        output[f"Brier_{horizon}m"] = float(brier[index])
    return output


def save_data_audit(dev, temporal, external) -> None:
    audit_dir = ROOT / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, data in [
        ("Development", dev),
        ("Temporal validation", temporal),
        ("External validation", external),
    ]:
        rows.append(
            {
                "cohort": cohort,
                "n": len(data),
                "deaths": int(data.OS_event.sum()),
                "censored": int((data.OS_event == 0).sum()),
                "grade_other_unknown": int(data.SPM_grade_group.eq("Other / unknown").sum()),
            }
        )
    pd.DataFrame(rows).to_csv(audit_dir / "analysis_data_audit.csv", index=False)
