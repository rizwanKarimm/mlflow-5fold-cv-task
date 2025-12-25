import os
import pandas as pd
import joblib

WORKDIR = os.path.join(os.getcwd(), "workspace")
OUTPUT_DIR = os.path.join(WORKDIR, "output")

def test_leaderboard_exists():
    leaderboard_path = os.path.join(OUTPUT_DIR, "leaderboard.csv")
    assert os.path.exists(leaderboard_path), "leaderboard.csv is missing!"
    df = pd.read_csv(leaderboard_path)
    assert not df.empty, "leaderboard.csv is empty!"

def test_model_files_exist():
    models = [f for f in os.listdir(OUTPUT_DIR) if f.startswith("model_") and f.endswith(".pkl")]
    assert len(models) > 0, "No model .pkl files found!"

def test_plots_exist():
    cm_plots = [f for f in os.listdir(OUTPUT_DIR) if f.startswith("cm_") and f.endswith(".png")]
    pr_plots = [f for f in os.listdir(OUTPUT_DIR) if f.startswith("pr_") and f.endswith(".png")]
    assert len(cm_plots) > 0, "No confusion matrix plots found!"
    assert len(pr_plots) > 0, "No PR curve plots found!"

def test_models_loadable():
    models = [f for f in os.listdir(OUTPUT_DIR) if f.startswith("model_") and f.endswith(".pkl")]
    for model_file in models:
        model_path = os.path.join(OUTPUT_DIR, model_file)
        model = joblib.load(model_path)
        assert model is not None, f"Failed to load model {model_file}"
