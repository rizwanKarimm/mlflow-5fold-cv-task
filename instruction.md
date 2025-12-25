# MLflow Resumable 5-Fold Cross-Validation CLI

## Objective
Build a Python command-line tool (CLI) that runs a resumable
5-fold cross-validation machine learning pipeline with
hyperparameter search using MLflow.

## Requirements
- CLI must be non-interactive
- Use 5-fold cross-validation
- Track experiments using MLflow
- Use parent and nested MLflow runs
- Support resume execution
- Log metrics, parameters, and artifacts
- Generate leaderboard.csv
- Register best model in MLflow Model Registry

## Artifacts
- ROC curve
- Precision-Recall curve
- Confusion matrix
- Serialized model

## Constraints
- No root access
- No internet at runtime
- No hard-coded outputs

## Expected Output
- leaderboard.csv
- MLflow runs and registered model
