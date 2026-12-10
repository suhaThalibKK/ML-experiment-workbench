"""Experiment 2: numerically stable Gaussian Naive Bayes from scratch."""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = BASE_DIR / "data" / "naiv.csv"
FEATURES = ["glucose", "bloodpressure"]
TARGET = "diabetes"


class GaussianNBFromScratch:
    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or not len(X) or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("Expected finite 2-D features and matching labels.")
        self.classes_ = np.unique(y)
        self.means_ = np.array([X[y == label].mean(axis=0) for label in self.classes_])
        variances = np.array([X[y == label].var(axis=0) for label in self.classes_])
        # Match the small variance adjustment used in the lab record.
        self.variances_ = variances + 1e-6
        self.log_priors_ = np.log([np.mean(y == label) for label in self.classes_])
        return self

    def joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        # Evaluate log Gaussian densities directly; never take log(exp(...)).
        return self.log_priors_ - 0.5 * np.sum(
            np.log(2 * np.pi * self.variances_)
            + (X[:, None, :] - self.means_) ** 2 / self.variances_, axis=2
        )

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]


def split_rows(count):
    # Match np.random.seed(42) followed by np.random.shuffle in the record.
    rows = np.arange(count)
    np.random.RandomState(42).shuffle(rows)
    split = int(0.8 * count)
    return rows[:split], rows[split:]


def main(path=DATA_FILE):
    # Step 1: Load naiv.csv and separate measurements from the diabetes label.
    data = pd.read_csv(path)
    columns = FEATURES + [TARGET]
    if not set(columns).issubset(data.columns):
        raise ValueError("naiv.csv must contain glucose, bloodpressure and diabetes.")
    X = data[FEATURES].to_numpy(dtype=float)
    y = data[TARGET].to_numpy()
    if not np.isfinite(X).all() or set(y) != {0, 1}:
        raise ValueError("Expected finite measurements and both diabetes labels 0 and 1.")
    print("First 5 rows of the dataset:")
    print(data[columns].head())

    # Step 2: Shuffle with seed 42 and take the first 80% for training.
    train, test = split_rows(len(y))
    X_train, X_test = X[train], X[test]
    y_train, y_test = y[train], y[test]
    if set(y_train) != {0, 1}:
        raise ValueError("The shuffled training rows must contain both diabetes labels.")

    # Step 3: Learn each class's prior, means and variances from training rows.
    model = GaussianNBFromScratch().fit(X_train, y_train)
    # Step 4: Score all classes for each test row and pick the largest.
    predictions = model.predict(X_test)
    # Step 5: Print accuracy and the first five actual/predicted pairs.
    accuracy = np.mean(predictions == y_test)
    print(f"\nAccuracy of Naive Bayes classifier: {accuracy:.2%}")
    print("\nSample Predictions:")
    print(pd.DataFrame({"Actual": y_test, "Predicted": predictions}).head())
    return model, X_test, y_test, predictions


if __name__ == "__main__":
    main()
