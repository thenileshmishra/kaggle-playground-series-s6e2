import argparse
import os
from typing import Dict, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split


TARGET_COL = "Heart Disease"
DEFAULT_EXPERIMENT = "kaggle-heart-disease"


def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.exists(train_path):
        fallback = "data/df_clean.csv"
        if os.path.exists(fallback):
            print(f"Train file not found: {train_path}. Using {fallback} instead.")
            train_path = fallback
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def prepare_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    y_raw = train_df[TARGET_COL]
    if y_raw.dtype == object:
        y = y_raw.map({"Presence": 1, "Absence": 0})
    else:
        y = y_raw
    y = y.astype(int)

    X = train_df.drop(columns=[TARGET_COL])
    test_ids = test_df["id"] if "id" in test_df.columns else pd.Series(np.arange(len(test_df)))

    if "id" in X.columns:
        X = X.drop(columns=["id"])
    test_X = test_df.drop(columns=["id"]) if "id" in test_df.columns else test_df.copy()

    return X, y, test_X, test_ids


def evaluate_metrics(y_true: pd.Series, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def tune_model(
    model,
    param_distributions: Dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int,
    n_iter: int,
    seed: int,
):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="roc_auc",
        n_jobs=-1,
        cv=cv,
        random_state=seed,
        verbose=0,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, search.best_score_


def train_and_log_model(
    model_name: str,
    model,
    best_params: Dict[str, object],
    cv_score: float,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
) -> Tuple[object, Dict[str, float]]:
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(best_params)
        mlflow.log_metric("cv_roc_auc", cv_score)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_metrics(y_val, y_prob)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
    return model, metrics


def build_models(seed: int, use_gpu: bool):
    lgb_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
    }
    xgb_params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "auc",
        "random_state": seed,
        "n_jobs": -1,
    }
    if use_gpu:
        lgb_params["device_type"] = "gpu"
        xgb_params["tree_method"] = "gpu_hist"
        xgb_params["predictor"] = "gpu_predictor"

    return {
        "lightgbm": lgb.LGBMClassifier(**lgb_params),
        "xgboost": xgb.XGBClassifier(**xgb_params),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def build_param_spaces(seed: int) -> Dict[str, Dict[str, list]]:
    return {
        "lightgbm": {
            "n_estimators": [200, 400, 600],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [31, 63, 127],
            "max_depth": [-1, 5, 8],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_samples": [20, 40, 60],
            "random_state": [seed],
        },
        "xgboost": {
            "n_estimators": [200, 400, 600],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 4, 6],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5],
            "gamma": [0, 0.1, 0.2],
            "random_state": [seed],
        },
        "random_forest": {
            "n_estimators": [300, 500, 800],
            "max_depth": [None, 8, 16],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "random_state": [seed],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models and log to MLflow.")
    parser.add_argument("--train", default="raw_data/train.csv", help="Path to train CSV")
    parser.add_argument("--test", default="data/test.csv", help="Path to test CSV")
    parser.add_argument("--submission", default="data/submission.csv", help="Output submission path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cv", type=int, default=3, help="CV folds for tuning")
    parser.add_argument("--n-iter", type=int, default=20, help="Random search iterations")
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Enable GPU params for LightGBM/XGBoost",
    )
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help="MLflow experiment name",
    )
    args = parser.parse_args()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)

    train_df, test_df = load_data(args.train, args.test)
    X, y, test_X, test_ids = prepare_features(train_df, test_df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    models = build_models(args.seed, args.use_gpu)
    param_spaces = build_param_spaces(args.seed)
    results = {}
    trained_models = {}

    for name, model in models.items():
        tuned_model, best_params, cv_score = tune_model(
            model,
            param_spaces[name],
            X_train,
            y_train,
            cv_splits=args.cv,
            n_iter=args.n_iter,
            seed=args.seed,
        )
        trained_model, metrics = train_and_log_model(
            name,
            tuned_model,
            best_params,
            cv_score,
            X_train,
            X_val,
            y_train,
            y_val,
        )
        results[name] = metrics
        trained_models[name] = trained_model

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = trained_models[best_name]

    with mlflow.start_run(run_name=f"{best_name}_full"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metric("val_roc_auc", results[best_name]["roc_auc"])
        mlflow.log_params(best_model.get_params())
        best_model.fit(X, y)
        mlflow.sklearn.log_model(best_model, "model")

    test_probs = best_model.predict_proba(test_X)[:, 1]
    submission = pd.DataFrame({"id": test_ids, TARGET_COL: test_probs})
    submission.to_csv(args.submission, index=False)

    print("Validation metrics:")
    for name, metrics in results.items():
        print(f"- {name}: {metrics}")
    print(f"Best model: {best_name}")
    print(f"Submission saved to: {args.submission}")


if __name__ == "__main__":
    main()
