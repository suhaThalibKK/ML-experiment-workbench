"""Export the exact-input reference runs used by the workbench."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, silhouette_score

DATASETS = {1: "weather", 3: "spam", 4: "heart", 5: "iris_cv", 6: "iris_cv", 8: "diabetes"}
PROGRAMS = {
    1: "01_id3.py", 3: "03_document_classifier.py", 4: "04_heart_bayesian_network.py",
    5: "05_em_kmeans.py", 6: "06_knn.py", 8: "08_google_colab.py",
}
DETAILS = {
    3: ("Classify the reference SMS messages from word counts.", "Multinomial Naive Bayes", 6,
        "Upload the reference spam.csv with v1 (label) and v2 (message)."),
    4: ("Reproduce the lab record’s Categorical Naive Bayes fallback with a fixed Bayesian network.",
        "Categorical Naive Bayes fallback", 8,
        "Upload the reference heart.csv with recoded features including trtbps and thalachh, and the binary output label."),
    5: ("Compare K-Means and EM on the same standardized reference Iris measurements.",
        "K-Means and Gaussian mixture", 11,
        "Upload the reference iris.csv with four numeric measurements and the variety label."),
    6: ("Classify reference Iris rows using three nearby training examples and the original measurements.",
        "KNN · k = 3", 13,
        "Upload the reference iris.csv with four numeric measurements and the variety label."),
    8: ("Run the lab record’s Logistic Regression practical in Google Colab.",
        "Logistic regression", 17,
        "Upload the reference diabetes.csv with eight numeric inputs and the Outcome label."),
}


def heart_model(module, fitted, raw, test, cuts, results, matrix):
    target = module.TARGET
    features = module.FEATURES
    states = {target: [0, 1], **{name: list(range(size)) for name, size in zip(features, fitted.n_categories_)}}
    rules = {}
    cpds = [{"variable": target, "variables": [target], "cardinality": [2],
             "states": {target: states[target]}, "values": np.exp(fitted.class_log_prior_)}]
    for name, log_probs in zip(features, fitted.feature_log_prob_):
        domain = states[name]
        rules[name] = ({"median": raw[name].median(), "cut_points": cuts[name]} if name in cuts
                       else {"mode": raw[name].mode()[0], "states": domain})
        cpds.append({"variable": name, "variables": [name, target], "cardinality": [len(domain), 2],
                     "states": {name: domain, target: states[target]}, "values": np.exp(log_probs.T).ravel()})
    predictions = results[[target, "pred_output", "pred_prob_output1"]].rename(
        columns={target: "actual", "pred_output": "predicted", "pred_prob_output1": "p_presence"}
    ).rename_axis("row").reset_index()
    return {
        "target": target, "features": features, "continuous": module.CONTINUOUS, "states": states,
        "rules": rules, "cpds": cpds, "edges": [[target, name] for name in features],
        "defaultRaw": raw.loc[test.index[0], features].to_dict(),
        "defaultDiscrete": test.iloc[0][features].to_dict(), "firstPresence": results.iloc[0]["pred_prob_output1"],
        "predictions": predictions.to_dict("records"), "matrix": matrix,
    }


def export_run(number, assets):
    program = assets / PROGRAMS[number]
    spec = importlib.util.spec_from_file_location(f"reference_exp{number}", program)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    key = DATASETS[number]
    module.DATA_FILE = assets / f"{key}.csv"
    encoding = "latin-1" if number == 3 else "utf-8"
    data = pd.read_csv(module.DATA_FILE, encoding=encoding, usecols=["v1", "v2"] if number == 3 else None)
    with TemporaryDirectory() as temp, redirect_stdout(StringIO()) as stdout:
        module.RESULTS_DIR = Path(temp)
        # The KNN script writes results beside the program's BASE_DIR.
        module.BASE_DIR = Path(temp)
        result = module.main()
        files = {p.name: p.read_bytes() for p in Path(temp).rglob("*") if p.is_file()}
    output = stdout.getvalue()
    update = {"source": program.read_text(), "output": output}
    dataset = {"columns": list(data), "rows": data.values.tolist(), "count": len(data)}
    if number == 1:
        def as_json(node):
            return {"prediction": str(node.prediction), "attribute": node.attribute,
                    "children": {str(k): as_json(v) for k, v in node.children.items()}}
        return update, key, dataset, "id3", as_json(result), files

    if number == 3:
        pipeline, train, test, matrix = result
        vectorizer, model = (step for _, step in pipeline.steps)
        tn, fp, fn, tp = matrix.ravel()
        name = "document"
        fitted = {"vocabulary": vectorizer.vocabulary_, "classes": model.classes_,
                  "featureLogProb": model.feature_log_prob_, "classLogPrior": model.class_log_prior_,
                  "matrix": matrix, "trainCount": len(train), "testCount": len(test)}
        split = f"{len(train):,} train · {len(test):,} test"
        metrics = [("Accuracy", (tn+tp)/len(test), f"{tn+tp:,} correct"),
                   ("Spam precision", tp/(tp+fp), f"{tp} of {tp+fp} flagged"),
                   ("Spam recall", tp/(tp+fn), f"{tp} of {tp+fn} actual spam")]
    elif number == 4:
        model, raw, test, cuts, results, matrix = result
        name = "heart"
        fitted = heart_model(module, model, raw, test, cuts, results, matrix)
        correct = matrix.trace()
        auc = roc_auc_score(test[module.TARGET], results["pred_prob_output1"])
        split = f"{len(raw)-len(test)} train · {len(test)} test"
        metrics = [("Test accuracy", correct/len(test), f"{correct} of {len(test)} correct"),
                   ("ROC AUC", f"{auc:.4f}", "Test ROC curve"), ("Features", "13", "Recoded heart measurements")]
    elif number == 5:
        km, em, scaled = result
        km_s, em_s = silhouette_score(scaled, km.labels_), silhouette_score(scaled, em.predict(scaled))
        name = "clustering"
        fitted = {"scaled": scaled, "kmeans": km.labels_, "em": em.predict(scaled),
                  "kmeansCenters": km.cluster_centers_, "emCenters": em.means_, "memberships": em.predict_proba(scaled),
                  "silhouette": {"kmeans": km_s, "em": em_s},
                  "iterations": em.n_iter_}
        split = "3 clusters · 4 measurements"
        metrics = [("K-Means silhouette", f"{km_s:.3f}", "10 initializations"),
                   ("EM silhouette", f"{em_s:.3f}", "1 initialization"),
                   ("EM iterations", str(em.n_iter_), "Gaussian mixture convergence")]
    elif number == 6:
        model, comparison, train, labels = result
        correct = comparison["correct"].sum()
        name = "knn"
        fitted = {"trainX": train.to_numpy(), "trainY": labels.to_numpy(), "trainRows": train.index.tolist(),
                  "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1], "features": list(train),
                  "default": comparison.iloc[0][list(train)].tolist(),
                  "predictions": comparison.rename_axis("row").reset_index().to_dict("records"),
                  "classes": model.classes_, "matrix": confusion_matrix(comparison["actual"], comparison["predicted"])}
        split = f"{len(train)} train · {len(comparison)} test"
        metrics = [("Test accuracy", correct/len(comparison), f"{correct} of {len(comparison)} correct"),
                   ("Neighbors", "k = 3", "Euclidean distance"), ("Scaling", "Raw", "Original measurements in cm")]
    else:
        _, test, actual, predicted = result
        name = "logistic"
        fitted = {"testCount": len(test), "matrix": confusion_matrix(actual, predicted)}
        split = f"{len(data)-len(test)} train · {len(test)} test"
        metrics = [("Accuracy", np.mean(actual == predicted), f"{np.sum(actual == predicted)} test rows correct"),
                   ("Precision", precision_score(actual, predicted), "Positive label 1"),
                   ("Recall", recall_score(actual, predicted), "Positive label 1"),
                   ("F1 score", f1_score(actual, predicted), "Positive label 1")]
    description, method, page, upload = DETAILS[number]
    filename = "iris.csv" if key == "iris_cv" else f"{key}.csv"
    update.update(description=description, method=method, referenceDataPage=page, uploadHelp=upload,
                  datasets=[key], uploadDatasets=[key], split=split, datasetLabel=f"{filename} · {len(data):,} records",
                  metrics=[{"label": label, "value": value if isinstance(value, str) else f"{value:.2%}", "note": note}
                           for label, value, note in metrics])
    if number == 8:
        update["title"] = "Logistic Regression in Google Colab"
    return update, key, dataset, name, fitted, files
