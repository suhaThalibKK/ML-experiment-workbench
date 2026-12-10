"""Experiment 3: Multinomial Naive Bayes on the record's SMS data."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = BASE_DIR / "data" / "spam.csv"


def main():
    # Step 1: Read the two reference columns and check the labels.
    data = pd.read_csv(DATA_FILE, encoding="latin-1", usecols=["v1", "v2"])
    data = data.rename(columns={"v1": "label", "v2": "message"})[["label", "message"]]
    if data["message"].isna().any() or not data["label"].isin(["ham", "spam"]).all():
        raise ValueError("Expected messages with ham or spam labels.")
    sample = data.head().assign(label=data["label"].map({"ham": 0, "spam": 1}))
    print("\nSample Data Set\n", sample)
    print("\ncolumns\n", data.columns)

    # Step 2: Reproduce the record's split (20% training, 80% testing).
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"], test_size=0.8, random_state=42
    )
    # Step 3: Learn the vocabulary and the classifier on the training messages.
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    model.fit(X_train, y_train)
    # Step 4: Predict the labels and measure performance with spam as positive.
    predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    print("\nAccuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions, pos_label="spam", zero_division=0))
    print("Recall:", recall_score(y_test, predictions, pos_label="spam", zero_division=0))
    print("Confusion Matrix:\n", matrix)
    return model, X_train, X_test, matrix


if __name__ == "__main__":
    main()
