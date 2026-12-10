"""Experiment 8: run the record's logistic regression practical in Colab."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = BASE_DIR / "data" / "diabetes.csv"
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"


def main():
    # Step 1: Read the reference measurements and the Outcome label.
    data = pd.read_csv(DATA_FILE)
    X, y = data[FEATURES], data[TARGET]
    # Step 2: Use the record's seed-42 70/30 split.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
    # Step 3: Fit logistic regression on training rows and predict test labels.
    model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    predictions = model.predict(X_test)
    # Step 4: Compare predictions with the test labels (positive class = 1).
    print("precision :", precision_score(y_test, predictions, zero_division=0))
    print("recall_score :", recall_score(y_test, predictions, zero_division=0))
    print("f1_score :", f1_score(y_test, predictions, zero_division=0))
    print("accuracy", accuracy_score(y_test, predictions))
    return model, X_test, y_test, predictions


if __name__ == "__main__":
    main()
