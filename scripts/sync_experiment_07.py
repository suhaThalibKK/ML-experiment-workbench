"""Refresh Experiment 7 resources from the bundled standalone Colab notebook."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from textwrap import indent
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from sklearn.metrics import confusion_matrix


ASSETS = Path(__file__).resolve().parents[1] / "dist" / "assets"
NOTEBOOK = "Experiment_07_Five_Fold_Cross_Validation.ipynb"
PROGRAM = "07_five_fold_cv.py"
DATASET = "iris_cv.csv"

DATASET_CREDIT = (
    "| `iris_cv.csv` | Experiment 7 uses the 150 Iris rows embedded in "
    "`References/colab_reference.html`. Original order, measurement columns, "
    "and the `variety` label are retained. The workbench's other Iris "
    "experiments use `iris.csv`. |"
)


def notebook_cells(notebook):
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"}


def make_program(cells):
    loader = cells["load-dataset"].split("\n\n", 1)[1]
    loader = loader.replace(
        "Use a CSV uploaded through the Colab Files panel.",
        "Use a local iris.csv in the current working directory.",
    )
    imports, body = cells["five-fold-program"].removeprefix("import pandas as pd\n").split("\n\n", 1)
    body = body.replace("results = []", "results = []\nfold_results = []")
    body = body.replace(
        "    actual = y.iloc[validation_rows]",
        "    actual = y.iloc[validation_rows]\n    fold_results.append((validation_rows, actual, predicted))",
    )
    main = "\n\n".join((loader, body)) + "\nreturn scores, fold_results"
    return (
        '"""Experiment 7: reference KFold program from the standalone Colab notebook."""\n\n'
        "from io import StringIO\n\nimport pandas as pd\n" + imports +
        "\n\n\ndef main():\n" + indent(main, "    ") +
        "\n\n\n" + cells["embedded-iris"] +
        '\n\n\nif __name__ == "__main__":\n    main()\n'
    )


def run_program(program):
    namespace = {"__name__": "experiment_07"}
    exec(compile(program, PROGRAM, "exec"), namespace)
    output = StringIO()
    with redirect_stdout(output):
        scores, fold_results = namespace["main"]()
    iris = pd.read_csv(StringIO(namespace["iris_csv"]))
    assert sorted(row for rows, _, _ in fold_results for row in rows) == list(range(len(iris)))
    return iris, scores, output.getvalue(), fold_results


def fold_model(iris, scores, fold_results):
    classes = sorted(iris["variety"].unique())
    folds = []
    for i, (validation, actual, predicted) in enumerate(fold_results, 1):
        matrix = confusion_matrix(actual, predicted, labels=classes)
        assert matrix.trace() / len(validation) == scores.loc[i, "Accuracy"]
        folds.append({
            "fold": i,
            "accuracy": scores.loc[i, "Accuracy"],
            "precision": scores.loc[i, "Precision"],
            "recall": scores.loc[i, "Recall"],
            "f1": scores.loc[i, "F1-score"],
            "validationRows": validation.tolist(),
            "matrix": matrix.tolist(),
        })
    return {
        "folds": folds, "classes": classes,
        "means": {"accuracy": scores["Accuracy"].mean(), "precision": scores["Precision"].mean(),
                  "recall": scores["Recall"].mean(), "f1": scores["F1-score"].mean()},
        "sampleAccuracyStd": scores["Accuracy"].std(ddof=1),
    }


def update_provenance(text):
    lines = text.splitlines()
    if not any(line.startswith("| `iris_cv.csv`") for line in lines):
        idx = next(i for i, line in enumerate(lines) if line.startswith("| `iris.csv`"))
        lines.insert(idx + 1, DATASET_CREDIT)
    return ("\n".join(lines) + "\n").encode()


def replace_section(text, start, end, replacement):
    before = text.index(start)
    after = text.index(end, before + len(start))
    return text[:before] + replacement + "\n\n" + text[after:]


def update_archive(path, program, output, data, iris, scores, standalone, provenance):
    result = BytesIO()
    prefix = "computing_lab1/"
    with ZipFile(path) as original, ZipFile(result, "w", ZIP_DEFLATED) as updated:
        def read(name):
            return original.read(prefix + name).decode("utf-8")

        manifest = json.loads(read("data/manifest.json"))
        manifest[DATASET] = {"sha256": sha256(data).hexdigest(), "bytes": len(data),
                             "rows": len(iris), "columns": list(iris.columns)}
        manifest["SOURCES.md"] = {"sha256": sha256(provenance).hexdigest(), "bytes": len(provenance)}
        means = scores.mean()
        fold_accuracies = ", ".join(f"{value:.3f}" for value in scores["Accuracy"])
        readme = replace_section(
            read("README.md"), "### 7. Five-fold cross validation", "### 8.",
            f"""### 7. Five-fold cross validation - `07_five_fold_cv.py`

**Aim:** Compare accuracy, macro precision, macro recall and macro F1 across five folds.

**Method:** Shuffle the 150 reference Iris rows with a fixed seed, then use `KFold` to form five groups. Train a fresh entropy decision tree on four folds and score the remaining fold. Report each score and its mean.

**Data:** Option A uses the embedded reference Iris data. To use Option B, copy `data/iris_cv.csv` to `iris.csv` in the working directory or supply your own `iris.csv`, then switch the commented loader lines. The original `data/iris.csv` is used by the other Iris experiments.

**Observed scores:** Fold accuracies are `{fold_accuracies}`. The mean scores are accuracy `{means["Accuracy"]:.3f}`, macro precision `{means["Precision"]:.3f}`, macro recall `{means["Recall"]:.3f}` and macro F1 `{means["F1-score"]:.3f}`.

**Files:** `Experiment_07_Five_Fold_Cross_Validation.ipynb` is the standalone lesson. Captured run and exported tables are in `results/07_five_fold_cv.txt`, `results/five_fold_scores.csv` and `results/five_fold_summary.csv`.""",
        )
        all_programs = replace_section(read("All_Programs.md"), "## 07 five fold cv", "## 08 google colab",
                                       "## 07 five fold cv\n\n```python\n" + program + "```")
        verifier = read("verify_algorithms.py").replace(
            "scores, coverage = cv.main()\n    assert scores.shape == (5, 4) and (coverage == 1).all()",
            "scores, fold_results = cv.main()\n    assert scores.shape == (5, 4)\n    assert sorted(row for rows, _, _ in fold_results for row in rows) == list(range(150))",
        ).replace(
            "scores, validation_rows = cv.main()\n    assert scores.shape == (5, 4)\n    assert sorted(validation_rows) == list(range(150))",
            "scores, fold_results = cv.main()\n    assert scores.shape == (5, 4)\n    assert sorted(row for rows, _, _ in fold_results for row in rows) == list(range(150))",
        )
        csv_scores = scores.rename_axis("fold").rename(columns={"Accuracy": "accuracy", "Precision": "precision_macro",
                                                                 "Recall": "recall_macro", "F1-score": "f1_macro"})
        summary = pd.DataFrame({"mean": csv_scores.mean(), "sample_std": csv_scores.std(ddof=1)})
        assurance = "Experiment 7’s revised KFold cell was rerun locally with the bundled Iris data."
        notebook_validation = read("results/notebook_validation.txt")
        if assurance not in notebook_validation:
            notebook_validation = notebook_validation.rstrip() + "\n" + assurance + "\n"
        replacements = {
            PROGRAM: program, "README.md": readme, "All_Programs.md": all_programs,
            "verify_algorithms.py": verifier, NOTEBOOK: standalone,
            "data/" + DATASET: data, "data/manifest.json": json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            "data/SOURCES.md": provenance, "results/07_five_fold_cv.txt": output,
            "results/five_fold_scores.csv": csv_scores.to_csv(), "results/five_fold_summary.csv": summary.to_csv(),
            "results/notebook_validation.txt": notebook_validation,
        }
        for entry in original.infolist():
            name = entry.filename.removeprefix(prefix)
            if name in replacements:
                updated.writestr(entry, replacements.pop(name))
            else:
                updated.writestr(entry, original.read(entry))
        for name, value in replacements.items():
            updated.writestr(prefix + name, value)
    return result.getvalue()


def sync(assets=ASSETS):
    notebook = (assets / NOTEBOOK).read_bytes()
    cells = notebook_cells(json.loads(notebook))
    program = make_program(cells)
    iris, scores, output, fold_results = run_program(program)
    data = cells["embedded-iris"].split('"""', 2)[1].lstrip("\n").encode()
    assert pd.read_csv(BytesIO(data)).equals(iris)
    model = fold_model(iris, scores, fold_results)

    package = assets / "Computing_Lab1_Programs.zip"
    source_file = assets / "DATA_SOURCES.md"
    lab_path = assets / "lab-data.json"
    lab = json.loads(lab_path.read_text())
    lab["datasets"]["iris_cv"] = {"columns": list(iris.columns), "rows": iris.values.tolist(), "count": len(iris)}
    lab["models"]["cv"] = model
    lab["experiments"][6].update({
        "description": "Compare accuracy, macro precision, recall and F1 across five shuffled KFold validation rounds.",
        "datasetLabel": "Reference Iris · 150 records", "method": "KFold + entropy decision tree",
        "datasets": ["iris_cv"], "filename": PROGRAM, "notebook": NOTEBOOK, "source": program, "output": output,
        "metrics": [
            {"label": "Mean accuracy", "value": f'{model["means"]["accuracy"]:.2%}', "note": "Across the five validation folds"},
            {"label": "Macro precision", "value": f'{model["means"]["precision"]:.3f}', "note": "Equal weight per class"},
            {"label": "Macro F1", "value": f'{model["means"]["f1"]:.3f}', "note": "Mean across five folds"},
        ],
    })
    provenance = update_provenance(source_file.read_text())
    archive = update_archive(package, program, output, data, iris, scores, notebook, provenance)

    (assets / PROGRAM).write_text(program)
    (assets / DATASET).write_bytes(data)
    lab_path.write_text(json.dumps(lab, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
    source_file.write_bytes(provenance)
    package.write_bytes(archive)


if __name__ == "__main__":
    sync()
