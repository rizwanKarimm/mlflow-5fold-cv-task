#!/usr/bin/env bash
set -e

echo "=== Oracle Solution Started ==="

# Set working directory INSIDE project (no root)
WORKDIR="$(pwd)/workspace"
mkdir -p $WORKDIR
cd $WORKDIR
echo "Working directory: $(pwd)"

# Create output directory
OUTPUT_DIR="$WORKDIR/output"
mkdir -p $OUTPUT_DIR

# Create synthetic dataset
echo "Creating synthetic dataset..."
python3 <<EOF
from sklearn.datasets import make_classification
import pandas as pd

X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=5,
    n_redundant=0,
    random_state=42
)

df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
df["target"] = y
df.to_csv("data.csv", index=False)
print("Dataset saved to data.csv")
EOF

# Create MLflow CLI script
echo "Creating MLflow CLI script..."
cat << 'EOF' > mlflow_cv_cli.py
import argparse
import os
import json
import mlflow
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    df = pd.read_csv(args.data)
    X = df.drop(columns=["target"])
    y = df["target"]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mlflow.set_experiment("mlflow_5fold_cv")

    with mlflow.start_run(run_name="parent_run") as parent_run:
        leaderboard = []

        for trial in range(args.trials):
            params = {"C": round(0.1 + trial*0.5, 2)}

            with mlflow.start_run(run_name=f"trial_{trial}", nested=True) as trial_run:
                mlflow.log_params(params)

                for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
                    fold_tag = f"trial_{trial}_fold_{fold}"

                    if args.resume:
                        existing = mlflow.search_runs(filter_string=f"tags.fold = '{fold_tag}'")
                        if len(existing) > 0:
                            print(f"Skipping {fold_tag}")
                            continue

                    with mlflow.start_run(run_name=f"fold_{fold}", nested=True):
                        mlflow.set_tag("fold", fold_tag)

                        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                        model = Pipeline([
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(C=params["C"], max_iter=1000))
                        ])

                        model.fit(X_train, y_train)
                        preds = model.predict(X_test)
                        probs = model.predict_proba(X_test)[:, 1]

                        acc = accuracy_score(y_test, preds)
                        roc = roc_auc_score(y_test, probs)

                        mlflow.log_metric("accuracy", acc)
                        mlflow.log_metric("roc_auc", roc)

                        # Confusion matrix
                        disp = ConfusionMatrixDisplay.from_predictions(y_test, preds)
                        cm_path = os.path.join(args.output, f"cm_trial{trial}_fold{fold}.png")
                        plt.savefig(cm_path)
                        plt.close()
                        mlflow.log_artifact(cm_path)

                        # PR curve
                        precision, recall, _ = precision_recall_curve(y_test, probs)
                        plt.plot(recall, precision)
                        pr_path = os.path.join(args.output, f"pr_trial{trial}_fold{fold}.png")
                        plt.savefig(pr_path)
                        plt.close()
                        mlflow.log_artifact(pr_path)

                        # Save model
                        model_path = os.path.join(args.output, f"model_trial{trial}_fold{fold}.pkl")
                        joblib.dump(model, model_path)
                        mlflow.log_artifact(model_path)

                        leaderboard.append({
                            "trial": trial,
                            "fold": fold,
                            "accuracy": acc,
                            "roc_auc": roc,
                            "params": json.dumps(params)
                        })

        lb_df = pd.DataFrame(leaderboard)
        leaderboard_path = os.path.join(args.output, "leaderboard.csv")
        lb_df.to_csv(leaderboard_path, index=False)
        mlflow.log_artifact(leaderboard_path)

        # Register best model
        best = lb_df.sort_values("roc_auc", ascending=False).iloc[0]
        best_model_path = os.path.join(args.output, f"model_trial{best.trial}_fold{best.fold}.pkl")

        mlflow.sklearn.log_model(
            joblib.load(best_model_path),
            artifact_path="best_model",
            registered_model_name="BestCVModel"
        )

if __name__ == "__main__":
    main()
EOF

# Run CLI
python3 mlflow_cv_cli.py --data data.csv --output output --trials 3 --resume

echo "=== Oracle Solution Finished ==="
