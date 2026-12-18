#!/usr/bin/env python3
"""Leakage-controlled 5x3 nested CV of four prespecified 10-domain OS models."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from model_common import (
    FULL_CATS,
    MODEL_INTERNAL,
    ROOT,
    SEED,
    fit_predict,
    load_cohorts,
    matrix,
    metrics,
    save_data_audit,
)


OUT = ROOT / "nested_cv"
CHECK = ROOT / "audit" / "nested_cv_checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
CHECK.mkdir(parents=True, exist_ok=True)

GRIDS = {
    "Ridge clinical Cox": [0.0, 0.001, 0.003, 0.01, 0.03, 0.1],
    "Elastic-net Cox": list(np.logspace(-4, -1, 8)),
    "Random survival forest": [(5, "sqrt"), (10, "sqrt"), (20, "sqrt"), (10, 0.5)],
    "XGBoost survival-AFT": [(2, 0.03, 400, 1.0), (3, 0.03, 500, 1.2), (3, 0.05, 350, 1.2)],
}
INTERPRETABLE = ["Ridge clinical Cox", "Elastic-net Cox"]
BLACK_BOX = ["Random survival forest", "XGBoost survival-AFT"]
BLACK_BOX_MIN_DELTA_C = 0.01
INTERPRETABLE_EQUIVALENCE_C = 0.005


def tune_inner(name, data, x, outer_fold):
    rows = []
    splits = list(
        StratifiedKFold(3, shuffle=True, random_state=SEED + outer_fold * 1000).split(
            x, data.OS_event
        )
    )
    for parameter in GRIDS[name]:
        values = []
        for inner_fold, (tr, te) in enumerate(splits, 1):
            train = data.iloc[tr].reset_index(drop=True)
            test = data.iloc[te].reset_index(drop=True)
            risk, sh, sg, _, _ = fit_predict(
                name,
                train,
                test,
                x.iloc[tr].reset_index(drop=True),
                x.iloc[te].reset_index(drop=True),
                parameter,
                SEED + outer_fold * 100 + inner_fold,
            )
            result = metrics(train, test, risk, sh, sg)
            values.append(result["Harrell_C"])
            rows.append(
                {
                    "outer_fold": outer_fold,
                    "inner_fold": inner_fold,
                    "model": name,
                    "parameter": repr(parameter),
                    **result,
                }
            )
        mean_score = float(np.mean(values))
        for row in rows[-len(splits):]:
            row["parameter_mean_inner_Harrell_C"] = mean_score
    table = pd.DataFrame(rows)
    summary = (
        table.groupby("parameter", as_index=False)["Harrell_C"].mean()
        .sort_values(["Harrell_C", "parameter"], ascending=[False, True])
    )
    best_repr = summary.iloc[0].parameter
    best = next(p for p in GRIDS[name] if repr(p) == best_repr)
    return best, table


def main():
    dev, temporal, external = load_cohorts()
    save_data_audit(dev, temporal, external)
    full = matrix(dev, FULL_CATS)
    n = len(dev)
    store = {
        name: {
            "risk": np.full(n, np.nan),
            "sh": np.full((n, 3), np.nan),
            "sg": np.full((n, 19), np.nan),
        }
        for name in MODEL_INTERNAL
    }
    tuning_rows = []
    outer_rows = []
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 100)
    for outer_fold, (tr, te) in enumerate(outer.split(full, dev.OS_event), 1):
        train = dev.iloc[tr].reset_index(drop=True)
        test = dev.iloc[te].reset_index(drop=True)
        train_full = full.iloc[tr].reset_index(drop=True)
        test_full = full.iloc[te].reset_index(drop=True)
        for model_name in MODEL_INTERNAL:
            xtr = train_full
            xte = test_full
            best, tuning = tune_inner(model_name, train, xtr, outer_fold)
            tuning_rows.append(tuning)
            risk, sh, sg, _, _ = fit_predict(
                model_name, train, test, xtr, xte, best, SEED + outer_fold * 10
            )
            store[model_name]["risk"][te] = risk
            store[model_name]["sh"][te, :] = sh
            store[model_name]["sg"][te, :] = sg
            result = metrics(train, test, risk, sh, sg)
            outer_rows.append(
                {
                    "outer_fold": outer_fold,
                    "model": model_name,
                    "selected_parameter": repr(best),
                    "outer_n": len(test),
                    "outer_events": int(test.OS_event.sum()),
                    **result,
                }
            )
            print(f"outer {outer_fold}/5: {model_name} complete; best={best}", flush=True)
        pd.concat(tuning_rows, ignore_index=True).to_csv(
            CHECK / "inner_tuning_checkpoint.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(outer_rows).to_csv(
            CHECK / "outer_performance_checkpoint.csv", index=False, encoding="utf-8-sig"
        )

    if any(np.isnan(v["risk"]).any() for v in store.values()):
        raise RuntimeError("Incomplete outer-fold predictions")

    fold_table = pd.DataFrame(outer_rows)
    summary_rows = []
    for model_name in MODEL_INTERNAL:
        q = fold_table.loc[fold_table.model.eq(model_name)]
        row = {"model": model_name}
        for metric_name in [
            "Harrell_C", "Uno_C_60m", "Mean_dynamic_AUC", "IBS_6_60m",
            "AUC_12m", "AUC_36m", "AUC_60m", "Brier_12m", "Brier_36m", "Brier_60m",
        ]:
            row[f"mean_{metric_name}"] = float(q[metric_name].mean())
            row[f"sd_{metric_name}"] = float(q[metric_name].std(ddof=1))
        # Pooled OOF Harrell C is included as a descriptive paired ranking statistic.
        row["pooled_OOF_Harrell_C"] = float(
            __import__("model_common").harrell(dev, store[model_name]["risk"])
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    interpretable = summary.loc[summary.model.isin(INTERPRETABLE)].copy()
    best_interpretable_c = float(interpretable.mean_Harrell_C.max())
    eligible = interpretable.loc[
        interpretable.mean_Harrell_C >= best_interpretable_c - INTERPRETABLE_EQUIVALENCE_C
    ].copy()
    complexity = {"Ridge clinical Cox": 1, "Elastic-net Cox": 2}
    eligible["complexity_rank"] = eligible.model.map(complexity)
    selected_interpretable = eligible.sort_values(
        ["mean_IBS_6_60m", "complexity_rank", "mean_Harrell_C"],
        ascending=[True, True, False],
    ).iloc[0]
    best_black = summary.loc[summary.model.isin(BLACK_BOX)].sort_values(
        "mean_Harrell_C", ascending=False
    ).iloc[0]
    delta = float(best_black.mean_Harrell_C - selected_interpretable.mean_Harrell_C)
    if delta >= BLACK_BOX_MIN_DELTA_C:
        selected = str(best_black.model)
        reason = (
            f"The best black-box candidate improved mean outer-fold Harrell C by {delta:.6f}, "
            f"meeting the prespecified {BLACK_BOX_MIN_DELTA_C:.2f} threshold."
        )
    else:
        selected = str(selected_interpretable.model)
        reason = (
            f"The best black-box gain in mean outer-fold Harrell C was {delta:.6f}, below "
            f"the prespecified {BLACK_BOX_MIN_DELTA_C:.2f} threshold. Among interpretable "
            f"models within {INTERPRETABLE_EQUIVALENCE_C:.3f} of the best interpretable "
            "Harrell C, lower IBS and then lower complexity determined selection."
        )
    summary["model_family"] = np.where(summary.model.isin(INTERPRETABLE), "Interpretable", "Black-box")
    summary["selected_final_model"] = summary.model.eq(selected)
    summary["selection_reason"] = reason

    fold_table.to_csv(OUT / "outer_fold_performance_all_models.csv", index=False, encoding="utf-8-sig")
    pd.concat(tuning_rows, ignore_index=True).to_csv(
        OUT / "inner_tuning_all_models.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(OUT / "candidate_model_comparison.csv", index=False, encoding="utf-8-sig")
    patient = pd.DataFrame(
        {
            "analysis_row": np.arange(1, len(dev) + 1),
            "OS_time_model": dev.OS_time_model,
            "OS_event": dev.OS_event,
        }
    )
    arrays = {}
    for model_name, values in store.items():
        patient[f"risk__{model_name}"] = values["risk"]
        key = re_key(model_name)
        arrays[f"{key}_risk"] = values["risk"]
        arrays[f"{key}_sh"] = values["sh"]
        arrays[f"{key}_sg"] = values["sg"]
    patient.to_csv(OUT / "nested_OOF_patient_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT / "nested_OOF_survival_predictions.npz", **arrays)
    spec = {
        "seed": SEED,
        "outer_folds": 5,
        "inner_folds": 3,
        "predictor_domains": [
            "SPM age",
            "log2(primary-to-SPM interval months + 1)",
            "sex",
            "race",
            "marital status (Married/Single/Other)",
            "primary oral site",
            "primary summary stage",
            "SPM anatomical site group",
            "SPM grade (five harmonized categories)",
            "SPM summary stage",
        ],
        "selected_model": selected,
        "selection_reason": reason,
        "black_box_minimum_delta_Harrell_C": BLACK_BOX_MIN_DELTA_C,
        "interpretable_equivalence_margin_Harrell_C": INTERPRETABLE_EQUIVALENCE_C,
        "validation_cohorts_used_for_selection": False,
        "development_n": len(dev),
        "development_events": int(dev.OS_event.sum()),
    }
    (OUT / "locked_selection_specification.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(spec, ensure_ascii=False, indent=2), flush=True)


def re_key(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise

