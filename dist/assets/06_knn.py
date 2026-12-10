"""Experiment 6: KNN with correct and incorrect predictions."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_FILE = BASE_DIR / "data" / "iris_cv.csv"
K = 3


def main():
    # Step 1: Read the features and species labels.
    data = pd.read_csv(DATA_FILE)
    target = next((c for c in data if c.lower() in {"species", "variety", "class"}), data.columns[-1])
    X = data.drop(columns=[c for c in data if c == target or c.lower() == "id"])
    X = X.apply(pd.to_numeric, errors="raise")
    y = data[target]
    # Step 2: Create the recorded training and test groups.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    # Step 3: Fit a three-neighbor classifier on the original training measurements.
    model = KNeighborsClassifier(n_neighbors=K)
    model.fit(X_train, y_train)
    # Step 4: Predict test labels by voting among the nearest neighbors.
    predictions = model.predict(X_test)
    # Step 5: List the correct and incorrect predictions, report accuracy and save the results.
    comparison = X_test.copy()
    comparison["actual"] = y_test
    comparison["predicted"] = predictions
    comparison["correct"] = comparison["actual"] == comparison["predicted"]
    for correct, title in [(True, "Correct predictions"), (False, "Wrong predictions")]:
        print(f"\n{title}:")
        subset = comparison[comparison["correct"] == correct]
        for index, row in subset.iterrows():
            print(f"Features:{X_test.loc[index].to_numpy()}| True Label:{row['actual']}| Predicted Label:{row['predicted']}")
    print(f"\nAccuracy:{accuracy_score(y_test, predictions):.2%}")
    out = BASE_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out / "knn_predictions.csv", index_label="row")
    return model, comparison, X_train, y_train


if __name__ == "__main__":
    main()
