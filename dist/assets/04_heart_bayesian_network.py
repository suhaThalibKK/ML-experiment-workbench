"""Experiment 4: reproduce the record's Categorical Naive Bayes fallback."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = BASE_DIR / "data" / "heart.csv"
RESULTS_DIR = BASE_DIR / "results"
TARGET = "output"
CONTINUOUS = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
FEATURES = ["age", "sex", "cp", "trtbps", "chol", "fbs", "restecg", "thalachh",
            "exng", "oldpeak", "slp", "caa", "thall"]


def main():
    # Step 1: Load the recoded heart measurements and the binary output label.
    raw = pd.read_csv(DATA_FILE)[FEATURES + [TARGET]].apply(pd.to_numeric)
    if not np.isfinite(raw.to_numpy()).all() or set(raw[TARGET]) != {0, 1}:
        raise ValueError("Expected complete heart measurements and output labels 0 and 1.")
    data = raw.copy()
    print("Loaded dataset:", DATA_FILE.name)
    print("Dataset shape:", data.shape)
    print("Columns:", list(data.columns))

    # Step 2: Reproduce the record's full-data tertiles before the split.
    # For an independent evaluation, learn bin boundaries from training rows only.
    print("Continuous features to discretize:", CONTINUOUS)
    cuts = {}
    for name in CONTINUOUS:
        cuts[name] = np.percentile(data[name], [100 / 3, 200 / 3])
        data[name] = np.searchsorted(cuts[name], data[name], side="right")
    print("Value counts for discretized features (example):")
    for name in CONTINUOUS:
        print(name, data[name].value_counts().sort_index().to_dict())

    # Step 3: Use the record's stratified 70/30 split with seed 42.
    train, test = train_test_split(data, test_size=0.3, random_state=42, stratify=data[TARGET])
    print("Train/Test shapes:", train.shape, test.shape)
    print("Target distribution (train):\n", train[TARGET].value_counts(normalize=True))
    print("Target distribution (test):\n", test[TARGET].value_counts(normalize=True))

    # Step 4: Fit the fallback. In its network, output is the parent of every feature.
    model = CategoricalNB(min_categories=(data[FEATURES].max() + 1).to_numpy())
    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])
    probabilities = model.predict_proba(test[FEATURES])[:, 1]

    # Step 5: Print the recorded metrics and save the predictions and evaluation plot.
    print("\nUsing Naive Bayes (sklearn CategoricalNB) as fallback demonstration.")
    print("\n=== Naive Bayes (fallback) Evaluation on Test Set ===")
    print(f"Accuracy: {accuracy_score(test[TARGET], predictions):.4f}")
    print(f"ROC AUC: {roc_auc_score(test[TARGET], probabilities):.4f}")
    print("\nClassification report:\n", classification_report(test[TARGET], predictions, digits=4))
    matrix = confusion_matrix(test[TARGET], predictions)
    print("Confusion matrix:\n", matrix)
    results = test.assign(pred_prob_output1=probabilities, pred_output=predictions)
    print(results.head(12).to_string())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "heart_predictions.csv", index_label="row")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(test[TARGET], probabilities, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("ROC curve (Categorical Naive Bayes)")
    ConfusionMatrixDisplay(matrix).plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title("Confusion matrix (Categorical Naive Bayes)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "heart_evaluation.png", dpi=160)
    plt.close(fig)
    return model, raw, test, cuts, results, matrix


if __name__ == "__main__":
    main()
