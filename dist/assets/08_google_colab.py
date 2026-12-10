"""Experiment 8: Python, NumPy, pandas, plots, files and ML in Google Colab.

This script also runs locally. Colab-only upload/Drive/download examples are in
the notebook's final section and are optional interactive steps.
"""
import platform
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


# Keep just one marks source active.
MARKS_FILE = None  # Option A: Use the embedded demonstration marks.
# MARKS_FILE = Path("marks.csv")  # Option B: Read your uploaded marks CSV.


def main():
    # Step 1: Connect to a CPU runtime and check Python.
    print("Python:", platform.python_version())
    print("Operating system:", platform.system())
    print("Hello, Google Colab!")
    # Step 2: Multiply a matrix using NumPy.
    matrix = np.array([[1, 2], [3, 4]])
    print("\nNumPy matrix:\n", matrix)
    print("Matrix product A @ A:\n", matrix @ matrix)
    # Step 3: Make a marks table and calculate its mean.
    if MARKS_FILE is None:
        frame = pd.DataFrame({"student": ["A", "B", "C"], "marks": [78, 85, 92]})
    else:
        frame = pd.read_csv(MARKS_FILE, usecols=["student", "marks"])[["student", "marks"]]
        frame["marks"] = pd.to_numeric(frame["marks"], errors="raise")
        if frame.empty or frame["student"].isna().any() or not frame["marks"].between(0, 100).all():
            raise ValueError("Provide at least one named student with marks from 0 to 100.")
    print("\npandas DataFrame:\n", frame.to_string(index=False))
    print("Mean mark:", frame["marks"].mean())
    # Step 4: Save and reopen the CSV. Create a chart.
    out = BASE_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "colab_demo.csv", index=False)
    reloaded = pd.read_csv(out / "colab_demo.csv")
    print("CSV saved and read back:", reloaded.equals(frame))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(frame["student"], frame["marks"], color="#277da1")
    ax.set(xlabel="Student", ylabel="Marks", title="Google Colab: plotting example", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(out / "colab_demo.png", dpi=160)
    plt.close(fig)

    # Step 5: Run a small Iris example and inspect its held-out score.
    dataset = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=0.2, random_state=42, stratify=dataset.target
    )
    start = perf_counter()
    model = GaussianNB().fit(X_train, y_train)
    print(f"\nIris test accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
    print(f"Fit and prediction time: {perf_counter() - start:.4f} seconds (machine-dependent)")
    print("Results saved in:", out)
    print("These experiments run on a CPU; a GPU is not required.")


if __name__ == "__main__":
    main()
