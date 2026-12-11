"""Baseline hydration prediction regression model for HPSND-24.

Trains and evaluates two baselines strictly on the leak-free splits produced by
HPSND-23 (`data/processed/model_ready_{train,val,test}.csv`):
1. Naive Baseline: predicts the training-set mean daily water intake (L/day).
2. Ridge Linear Regression Baseline: L2-regularized least squares fitted on the
   9 input-only features listed in `data/processed/feature_manifest.json`
   (excluding `target_hydration_level_good` to prevent target leakage).

Reports MAE, RMSE, R^2 across train / validation / test splits, 95% bootstrap
confidence intervals on the test split, learned feature coefficients, and
slice-based error analysis across Gender, Activity Level, and Weather.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_manifest(manifest_path: Path) -> tuple[list[str], str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = list(manifest["regression_features"])
    target = str(manifest["targets"]["regression"])
    # Hard leakage assertion
    for f in features:
        if "hydration" in f.lower() or "target" in f.lower() or "intake" in f.lower():
            raise ValueError(f"Potential target leakage detected in feature list: {f}")
    return features, target


def load_split(csv_path: Path, features: list[str], target: str) -> tuple[list[list[float]], list[float], list[dict[str, float]]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split file not found: {csv_path}")
    X: list[list[float]] = []
    y: list[float] = []
    raw_rows: list[dict[str, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {k: float(v) for k, v in row.items()}
            X.append([parsed[col] for col in features])
            y.append(parsed[target])
            raw_rows.append(parsed)
    return X, y, raw_rows


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting."""
    n = len(b)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Singular matrix encountered while solving normal equations.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def fit_ridge_regression(
    X: list[list[float]],
    y: list[float],
    alpha: float = 1.0,
) -> tuple[float, list[float]]:
    """Fit Ridge regression with unpenalized intercept: min ||Xw + b - y||^2 + alpha*||w||^2."""
    n = len(X)
    if n == 0:
        raise ValueError("Cannot fit Ridge regression on empty dataset.")
    p = len(X[0])
    d = p + 1  # index 0 is intercept

    xtx = [[0.0] * d for _ in range(d)]
    xty = [0.0] * d

    for row, yi in zip(X, y):
        xr = [1.0, *row]
        for i in range(d):
            xri = xr[i]
            xty[i] += xri * yi
            row_i = xtx[i]
            for j in range(i, d):
                row_i[j] += xri * xr[j]

    for i in range(d):
        for j in range(i):
            xtx[i][j] = xtx[j][i]

    # L2 penalty on weights only (not intercept)
    for i in range(1, d):
        xtx[i][i] += alpha

    params = solve_linear_system(xtx, xty)
    return params[0], params[1:]


def predict_linear(X: list[list[float]], intercept: float, weights: list[float]) -> list[float]:
    return [intercept + sum(wj * xj for wj, xj in zip(weights, row)) for row in X]


def regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0}
    errors = [yt - yp for yt, yp in zip(y_true, y_pred)]
    mae = sum(abs(e) for e in errors) / n
    mse = sum(e * e for e in errors) / n
    rmse = math.sqrt(mse)
    mean_y = sum(y_true) / n
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    ss_res = sum(e * e for e in errors)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def bootstrap_ci(
    y_true: list[float],
    y_pred: list[float],
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    n = len(y_true)
    maes: list[float] = []
    rmses: list[float] = []
    r2s: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bt = [y_true[i] for i in idxs]
        bp = [y_pred[i] for i in idxs]
        m = regression_metrics(bt, bp)
        maes.append(m["mae"])
        rmses.append(m["rmse"])
        r2s.append(m["r2"])
    maes.sort()
    rmses.sort()
    r2s.sort()
    lo_i = max(0, int(0.025 * n_boot))
    hi_i = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "mae_95_ci": [maes[lo_i], maes[hi_i]],
        "rmse_95_ci": [rmses[lo_i], rmses[hi_i]],
        "r2_95_ci": [r2s[lo_i], r2s[hi_i]],
    }


def compute_slice_metrics(
    raw_rows: list[dict[str, float]],
    y_true: list[float],
    y_pred: list[float],
) -> dict[str, dict[str, dict[str, float | int]]]:
    act_labels = {0.0: "Low", 1.0: "Moderate", 2.0: "High"}
    wea_labels = {0.0: "Cold", 1.0: "Normal", 2.0: "Hot"}

    def slice_by(label_fn) -> dict[str, dict[str, float | int]]:
        buckets: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
        for r, yt, yp in zip(raw_rows, y_true, y_pred):
            lbl = label_fn(r)
            buckets[lbl][0].append(yt)
            buckets[lbl][1].append(yp)
        out: dict[str, dict[str, float | int]] = {}
        for k in sorted(buckets.keys()):
            bt, bp = buckets[k]
            m = regression_metrics(bt, bp)
            out[k] = {"count": len(bt), **m}
        return out

    return {
        "gender": slice_by(lambda r: "Male" if r["gender_male"] >= 0.5 else "Female"),
        "activity": slice_by(lambda r: act_labels.get(r["activity_ordinal"], str(r["activity_ordinal"]))),
        "weather": slice_by(lambda r: wea_labels.get(r["weather_ordinal"], str(r["weather_ordinal"]))),
    }


def render_report(payload: dict[str, Any]) -> str:
    naive = payload["naive_mean_baseline"]
    ridge = payload["ridge_linear_baseline"]
    ci = payload["test_bootstrap_95_ci"]

    lines = [
        "# Baseline Hydration Prediction Model Report (`HPSND-24`)",
        "",
        f"- **Generated (UTC):** `{payload['timestamp_utc']}`",
        f"- **Target:** `{payload['target']}` (L/day — regression)",
        f"- **Features Used ({len(payload['features'])}):** {', '.join(f'`{f}`' for f in payload['features'])}",
        f"- **Leakage Check:** `target_hydration_level_good` excluded from input features.",
        f"- **Best Ridge Alpha (selected on validation RMSE):** `{payload['selected_alpha']}`",
        "",
        "---",
        "",
        "## 1. Naive vs. Ridge Linear Regression Baseline",
        "",
        "| Model | Split | MAE (L/day) | RMSE (L/day) | R² |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| Naive (Train Mean = `{payload['train_mean_liters']} L`) | Train | {naive['train']['mae']} | {naive['train']['rmse']} | {naive['train']['r2']} |",
        f"| Naive (Train Mean = `{payload['train_mean_liters']} L`) | Validation | {naive['val']['mae']} | {naive['val']['rmse']} | {naive['val']['r2']} |",
        f"| Naive (Train Mean = `{payload['train_mean_liters']} L`) | Test | {naive['test']['mae']} | {naive['test']['rmse']} | {naive['test']['r2']} |",
        f"| **Ridge Linear Regression** (`alpha={payload['selected_alpha']}`) | **Train** | **{ridge['train']['mae']}** | **{ridge['train']['rmse']}** | **{ridge['train']['r2']}** |",
        f"| **Ridge Linear Regression** (`alpha={payload['selected_alpha']}`) | **Validation** | **{ridge['val']['mae']}** | **{ridge['val']['rmse']}** | **{ridge['val']['r2']}** |",
        f"| **Ridge Linear Regression** (`alpha={payload['selected_alpha']}`) | **Test** | **{ridge['test']['mae']}** | **{ridge['test']['rmse']}** | **{ridge['test']['r2']}** |",
        "",
        "### Test Split 95% Bootstrap Confidence Intervals (`n=300`)",
        f"- **MAE:** `{ridge['test']['mae']} L/day` (95% CI: `[{ci['mae_95_ci'][0]}, {ci['mae_95_ci'][1]}]`) — **{payload['mae_reduction_vs_naive_pct']}%** error reduction vs. naive mean baseline",
        f"- **RMSE:** `{ridge['test']['rmse']} L/day` (95% CI: `[{ci['rmse_95_ci'][0]}, {ci['rmse_95_ci'][1]}]`)",
        f"- **R²:** `{ridge['test']['r2']}` (95% CI: `[{ci['r2_95_ci'][0]}, {ci['r2_95_ci'][1]}]`)",
        "",
        "---",
        "",
        "## 2. Learned Linear Coefficients (Standardized Continuous Features)",
        "",
        f"- **Intercept:** `{payload['model_weights']['intercept']:+.6f}`",
        "",
        "| Feature | Coefficient |",
        "| --- | ---: |",
    ]
    for feat, coef in sorted(
        payload["model_weights"]["coefficients"].items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    ):
        lines.append(f"| `{feat}` | {coef:+.6f} |")

    lines.extend(["", "---", "", "## 3. Test-Set Slice Error Analysis", ""])
    for group_name, slices in payload["test_slice_metrics"].items():
        lines.extend(
            [
                f"### By {group_name.title()}",
                "| Slice | Count | MAE (L) | RMSE (L) | R² |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for sl, m in slices.items():
            lines.append(f"| {sl} | {m['count']:,} | {m['mae']} | {m['rmse']} | {m['r2']} |")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 4. Next Steps for `HPSND-25` (Candidate Model Comparison)",
            "- Benchmark non-linear models (**Random Forest**, **Gradient Boosting / XGBoost**, **MLP**) against this Ridge baseline using the exact same `model_ready_{train,val,test}.csv` splits.",
            "- Compare whether non-linear models improve upon this baseline's test RMSE/MAE, especially on the `Low` activity / `Cold` weather floor (`1.50 L` clipping effect) and `High` activity / `Hot` weather upper tail.",
            "",
        ]
    )
    return "\n".join(lines)


def train_and_evaluate(
    processed_dir: Path,
    report_path: Path,
    metrics_path: Path,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> dict[str, Any]:
    features, target = load_manifest(processed_dir / "feature_manifest.json")
    X_train, y_train, _ = load_split(processed_dir / "model_ready_train.csv", features, target)
    X_val, y_val, _ = load_split(processed_dir / "model_ready_val.csv", features, target)
    X_test, y_test, raw_test = load_split(processed_dir / "model_ready_test.csv", features, target)

    # 1. Naive mean baseline
    train_mean = statistics.mean(y_train)
    naive_metrics = {
        "train": regression_metrics(y_train, [train_mean] * len(y_train)),
        "val": regression_metrics(y_val, [train_mean] * len(y_val)),
        "test": regression_metrics(y_test, [train_mean] * len(y_test)),
    }

    # 2. Ridge baseline with validation selection over alpha
    best_alpha = alphas[0]
    best_val_rmse = float("inf")
    best_model = (0.0, [0.0] * len(features))
    for alpha in alphas:
        b, w = fit_ridge_regression(X_train, y_train, alpha=alpha)
        val_preds = predict_linear(X_val, b, w)
        val_m = regression_metrics(y_val, val_preds)
        if val_m["rmse"] < best_val_rmse:
            best_val_rmse = val_m["rmse"]
            best_alpha = alpha
            best_model = (b, w)

    intercept, weights = best_model
    train_preds = predict_linear(X_train, intercept, weights)
    val_preds = predict_linear(X_val, intercept, weights)
    test_preds = predict_linear(X_test, intercept, weights)

    ridge_metrics = {
        "train": regression_metrics(y_train, train_preds),
        "val": regression_metrics(y_val, val_preds),
        "test": regression_metrics(y_test, test_preds),
    }

    ci = bootstrap_ci(y_test, test_preds, n_boot=300, seed=42)
    slice_metrics = compute_slice_metrics(raw_test, y_test, test_preds)

    mae_reduction = (
        round(((naive_metrics["test"]["mae"] - ridge_metrics["test"]["mae"]) / naive_metrics["test"]["mae"]) * 100.0, 2)
        if naive_metrics["test"]["mae"] > 0
        else 0.0
    )

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target": target,
        "features": features,
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "train_mean_liters": round(train_mean, 4),
        "selected_alpha": best_alpha,
        "naive_mean_baseline": naive_metrics,
        "ridge_linear_baseline": ridge_metrics,
        "mae_reduction_vs_naive_pct": mae_reduction,
        "test_bootstrap_95_ci": ci,
        "model_weights": {
            "intercept": round(intercept, 6),
            "coefficients": {f: round(w, 6) for f, w in zip(features, weights)},
        },
        "test_slice_metrics": slice_metrics,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.write_text(render_report(payload), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train & evaluate HPSND-24 baseline regression model.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report", type=Path, default=Path("docs/baseline_model_report.md"))
    parser.add_argument("--metrics", type=Path, default=Path("data/processed/baseline_model_metrics.json"))
    args = parser.parse_args(argv)

    payload = train_and_evaluate(args.processed_dir, args.report, args.metrics)
    rm = payload["ridge_linear_baseline"]
    nm = payload["naive_mean_baseline"]
    print(f"Naive Test RMSE={nm['test']['rmse']} MAE={nm['test']['mae']} R2={nm['test']['r2']}")
    print(f"Ridge (alpha={payload['selected_alpha']}) Test RMSE={rm['test']['rmse']} MAE={rm['test']['mae']} R2={rm['test']['r2']}")
    print(f"MAE reduction vs naive: {payload['mae_reduction_vs_naive_pct']}%")
    print(f"Wrote {args.report} and {args.metrics}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
