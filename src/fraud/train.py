"""Train and compare the three models, with and without the balance columns.

Protocol (see notebooks/01_eda.ipynb for the measurements behind each choice):

- Temporal split on simulated time: train = first 70% of steps, validation = next 15%, test = last
  15%. Never random: a random split mixes past and future and hides the drift in the stream.
- Scope: TRANSFER and CASH_OUT, the only types where PaySim generates fraud. Other types still
  feed the feature state; the service accepts them by rule. FPR-based metrics are therefore
  computed against the transactions where fraud is possible, not inflated by easy negatives.
- Models: hand-written rules, logistic regression, LightGBM, each with the behavioural features
  only ("no_balance", the honest variant) and with the raw balance columns added ("balance").
- Validation is used for LightGBM early stopping and for the cost-based thresholds; test is
  touched once, for the final numbers.
- Everything is logged to MLflow; the no-balance LightGBM is registered as `fraud-detector` with
  the alias `champion`, which the scoring service will load.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fraud.build_features import FEATURES_PATH
from fraud.evaluation import CostConfig, cost_report, fit_thresholds, ranking_metrics
from fraud.features import FEATURE_NAMES

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402  (after the env var, which silences an import-time banner)
from mlflow.models import infer_signature  # noqa: E402

SEED = 42
SCOPE_TYPES = ("TRANSFER", "CASH_OUT")
TRAIN_FRACTION, VAL_FRACTION = 0.70, 0.15
BALANCE_COLUMNS = ["oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]
# Within the scope only TRANSFER vs CASH_OUT varies; the other type indicators are constant zero.
BASE_FEATURES = [f for f in FEATURE_NAMES if not f.startswith("type_")] + ["type_TRANSFER"]
VARIANTS = {"no_balance": BASE_FEATURES, "balance": BASE_FEATURES + BALANCE_COLUMNS}

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5050")  # make infra
EXPERIMENT = "paysim-fraud"
REGISTERED_MODEL = "fraud-detector"
RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class Split:
    train_end: int  # last step of train
    val_end: int  # last step of validation

    @classmethod
    def from_steps(cls, max_step: int) -> Split:
        return cls(
            round(TRAIN_FRACTION * max_step), round((TRAIN_FRACTION + VAL_FRACTION) * max_step)
        )

    def assign(self, step: pd.Series) -> pd.Series:
        return pd.Series(
            np.select([step <= self.train_end, step <= self.val_end], ["train", "val"], "test"),
            index=step.index,
        )


# --- models -------------------------------------------------------------------------------------


def rule_score(df: pd.DataFrame, variant: str) -> np.ndarray:
    """Baseline a fraud analyst would write on day one, as a ranking score.

    no_balance: "large payment to a recipient we have never seen": unknown recipients first,
    larger amounts first. balance: "the payment empties the account exactly" (the shortcut found
    in the EDA), then amount.
    """
    amount_log = df["amount_log"].to_numpy(dtype=float)
    if variant == "no_balance":
        flag = df["dest_tx_count_7d"].to_numpy() == 0
    else:
        flag = np.abs(df["amount"].to_numpy() - df["oldbalance_org"].to_numpy()) < 0.01
    return flag * 100.0 + amount_log


def make_logreg():
    # All features are non-negative and heavy-tailed: log1p, then standardise.
    return make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=SEED),
    )


def make_lgbm() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )


# --- training run -------------------------------------------------------------------------------


def load_scope(path: Path) -> tuple[pd.DataFrame, Split]:
    df = pd.read_parquet(path)
    split = Split.from_steps(int(df["step"].max()))
    df = df[df["type"].isin(SCOPE_TYPES)].copy()
    df["split"] = split.assign(df["step"])
    return df, split


def evaluate(name: str, variant: str, scores: dict, parts: dict, cost: CostConfig):
    """Fit thresholds on val, compute val and test metrics, log them to MLflow."""
    val = parts["val"]
    th = fit_thresholds(val["is_fraud"].to_numpy(), val["amount"].to_numpy(), scores["val"], cost)
    row = {
        "model": name,
        "variant": variant,
        "threshold_review": th.review,
        "threshold_block": th.block,
    }
    for split_name in ("val", "test"):
        part, s = parts[split_name], scores[split_name]
        y, amt = part["is_fraud"].to_numpy(), part["amount"].to_numpy()
        row |= {f"{split_name}_{k}": v for k, v in ranking_metrics(y, s).items()}
        row |= {f"{split_name}_{k}": v for k, v in cost_report(y, amt, s, th, cost).items()}
    mlflow.log_params({"model": name, "variant": variant})
    mlflow.log_params({f"cost_{k}": v for k, v in cost.as_dict().items()})
    mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)})
    return row, th


def predict(model, parts: dict, features: list[str]) -> dict[str, np.ndarray]:
    return {k: model.predict_proba(parts[k][features])[:, 1] for k in ("val", "test")}


def run(features_path: Path, cost: CostConfig) -> list[dict]:
    t0 = time.perf_counter()
    df, split = load_scope(features_path)
    parts = {k: df[df["split"] == k] for k in ("train", "val", "test")}
    split_stats = {
        k: {
            "n": len(v),
            "frauds": int(v["is_fraud"].sum()),
            "fraud_rate": float(v["is_fraud"].mean()),
        }
        for k, v in parts.items()
    }
    print(
        f"split: train steps 1-{split.train_end}, val to {split.val_end}, test after; {SCOPE_TYPES}"
    )
    for k, v in split_stats.items():
        print(f"  {k:5s} {v['n']:>9,} tx  {v['frauds']:>5,} frauds  ({v['fraud_rate']:.3%})")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    results, champion = [], None

    for variant, features in VARIANTS.items():
        y_train = parts["train"]["is_fraud"].to_numpy()
        x_train = parts["train"][features]
        example = parts["val"][features].head(5)

        with mlflow.start_run(run_name=f"rules-{variant}"):
            scores = {k: rule_score(parts[k], variant) for k in ("val", "test")}
            row, _ = evaluate("rules", variant, scores, parts, cost)
            results.append(row)

        with mlflow.start_run(run_name=f"logreg-{variant}"):
            start = time.perf_counter()
            logreg = make_logreg().fit(x_train, y_train)
            mlflow.log_param("features", ",".join(features))
            mlflow.log_metric("train_seconds", time.perf_counter() - start)
            row, _ = evaluate("logreg", variant, predict(logreg, parts, features), parts, cost)
            mlflow.sklearn.log_model(logreg, name="model", input_example=example)
            results.append(row)

        with mlflow.start_run(run_name=f"lgbm-{variant}") as active:
            start = time.perf_counter()
            lgbm = make_lgbm().fit(
                x_train,
                y_train,
                eval_X=(parts["val"][features],),
                eval_y=(parts["val"]["is_fraud"],),
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
            elapsed = time.perf_counter() - start
            mlflow.log_param("features", ",".join(features))
            mlflow.log_metrics({"train_seconds": elapsed, "best_iteration": lgbm.best_iteration_})
            row, th = evaluate("lightgbm", variant, predict(lgbm, parts, features), parts, cost)
            row["best_iteration"] = int(lgbm.best_iteration_)
            gain = lgbm.booster_.feature_importance(importance_type="gain")
            share = gain / gain.sum()
            row["feature_importance_gain"] = {
                f: round(float(g), 4)
                for f, g in sorted(zip(features, share, strict=True), key=lambda x: -x[1])
            }
            signature = infer_signature(example, lgbm.predict_proba(example)[:, 1])
            info = mlflow.lightgbm.log_model(
                lgbm, name="model", input_example=example, signature=signature
            )
            results.append(row)
            if variant == "no_balance":
                champion = (active.info.run_id, info, th, features)

        print(f"  {variant}: done ({time.perf_counter() - t0:.0f} s elapsed)")

    register_champion(*champion, cost)
    write_results(results, split, split_stats, cost)
    return results


def register_champion(run_id, model_info, th, features, cost: CostConfig) -> None:
    client = mlflow.MlflowClient()
    version = mlflow.register_model(model_info.model_uri, REGISTERED_MODEL)
    for key, value in {
        "threshold_review": th.review,
        "threshold_block": th.block,
        "features": json.dumps(features),
        "scope_types": json.dumps(SCOPE_TYPES),
        "cost_config": json.dumps(cost.as_dict()),
        "run_id": run_id,
    }.items():
        client.set_model_version_tag(REGISTERED_MODEL, version.version, key, str(value))
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", version.version)
    print(f"registered {REGISTERED_MODEL} v{version.version} as @champion")


def write_results(results: list[dict], split: Split, split_stats: dict, cost: CostConfig) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "split": {
            "train_end_step": split.train_end,
            "val_end_step": split.val_end,
            "scope": SCOPE_TYPES,
        }
        | {"stats": split_stats},
        "cost_config": cost.as_dict(),
        "models": results,
    }
    (RESULTS_DIR / "model_results.json").write_text(json.dumps(payload, indent=2) + "\n")

    table = pd.DataFrame(results)
    cols = {
        "model": "model",
        "variant": "variant",
        "test_pr_auc": "PR-AUC",
        "test_recall_at_1pct_fpr": "recall @1% FPR",
        "test_precision_at_50pct_recall": "precision @50% recall",
        "test_roc_auc": "ROC-AUC",
        "test_cost_saved_pct": "cost saved",
        "test_fraud_amount_stopped_pct": "fraud € stopped",
        "test_legit_flagged_rate": "legit flagged",
    }
    md = table[list(cols)].rename(columns=cols)
    for c in md.columns[2:]:
        md[c] = md[c].map(lambda v: f"{v:.3f}")
    header = (
        "<!-- generated by `make train` (src/fraud/train.py); do not edit -->\n"
        f"Test set: steps {split.val_end + 1}+, TRANSFER/CASH_OUT, "
        f"{split_stats['test']['n']:,} transactions, {split_stats['test']['frauds']:,} frauds. "
        f"Thresholds chosen on validation (steps {split.train_end + 1}-{split.val_end}).\n\n"
    )
    (RESULTS_DIR / "model_results.md").write_text(header + to_markdown(md) + "\n")
    print(md.to_string(index=False))


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    args = parser.parse_args()
    run(args.features, CostConfig())


if __name__ == "__main__":
    main()
