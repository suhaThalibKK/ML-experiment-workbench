# ML Lab Companion

An interactive machine learning companion for learners and instructors, covering all eight Computing Lab 1 experiments.

## Features

- Switch experiments using the desktop sidebar or mobile selector.
- Review structured results, plots and the full captured Python console output.
- Try ID3, Gaussian NB, document classification, Bayesian-network inference and KNN predictions using actual exported fitted parameters.
- Explore clustering coordinates and memberships, select cross-validation folds and calculate matrix products and student-mark summaries.
- Search and paginate the complete reference weather, Iris, SMS, heart and diabetes datasets; download each CSV.
- Read, copy and download the complete Python programs.
- Download the supplied printable record, each standalone study notebook and the complete program package.
- Share a direct link to a particular experiment and tab.

## Execution model

The Output views show the verified local Python runs, clearly labelled as captured outputs. The interactive panels calculate in the browser from the exported fitted models. The app does not claim to execute scikit-learn or pgmpy training on its web host. The full Python implementation is available to execute in Colab or locally.

The workbench uses the datasets and settings from the supplied printable record. Each notebook can run with its embedded reference data or load the same file through Colab Files.

| Experiment | Verified reference result |
| --- | --- |
| 1. ID3 | Same learned branches and **yes** for the record’s example. The console uses connected branch lines. |
| 2. Gaussian Naive Bayes | `naiv.csv`, 188/199 correct (**94.47%**) and matching sample predictions. |
| 3. Document classifier | SMS `spam.csv`, **97.82% accuracy**. The original 20% training split retains duplicates. |
| 4. Heart disease | **83.91% accuracy**, **0.9211 ROC AUC**, using the record’s Categorical Naive Bayes fallback. The record bins all rows before splitting, so this is a reproduction of its evaluation. |
| 5. EM and K-Means | Silhouette scores **0.475** for EM and **0.460** for K-Means. |
| 6. KNN | **98.33% accuracy**, 59/60 correct, with raw Iris measurements. |
| 7. Five-fold cross-validation | Matching fold scores and mean accuracy (**0.953**). |
| 8. Logistic Regression in Colab | **73.59% accuracy**, 170/231 correct. Colab basics accompany the record’s practical. |

All entered demonstration values stay in the browser. There are no analytics, remote form submissions or additional external script dependencies. Dataset provenance is available in the app downloads.

## Development

Project folder and suggested GitHub repository name: `ml-lab-companion`.

The static application is in `dist/`. Serve it over HTTP rather than opening `index.html` as a file:

```bash
python3 -m http.server 8766 --directory dist
```

With Node installed, run:

```bash
npm run check
```

`export_lab_data.py` rebuilds `lab-data.json` and the workbench figures from the Python programs and datasets in `dist/assets`. It requires the Python libraries listed in the download ZIP. The app has no runtime Python dependency.

Each experiment has a standalone notebook linked in its Python program tab. CSV-based
notebooks offer embedded data by default and an uploaded-file option. The Python program tab links each compatible CSV and, where applicable, the dataset example in the printable record. For local
Python runs, use the ZIP so the CSV files are placed in the expected data directory.

To refresh Experiment 7 after editing its bundled standalone notebook, run
`python3 scripts/sync_experiment_07.py` with pandas and scikit-learn installed.
This refreshes the script, CSV, browser results, and ZIP.
The workbench serves the supplied printable PDF separately.

## Validation

- Model checks compare all 87 heart posteriors, 199 Naive Bayes predictions and 60 KNN predictions with Python.
- All eight experiment output, interactive, dataset and source views checked in the browser.
- Dataset empty search and pagination, Wine's 13-feature input, ham/spam classification, cross-validation fold selection, matrix calculations and clustering controls checked interactively.
- Responsive desktop and mobile layouts checked.

The heart dataset explorer is educational, not clinically validated. Notebook and hardware operations specific to Colab remain in the provided notebook.

## Beginner learning mode

The first tab is now Learn step by step. All eight experiments have guided theory, worked calculations, visual stages and three understanding questions each (63 steps in total). The glossary explains features, labels, training, prediction and evaluation before the mathematics. Formula panels are optional. Each lesson ends with links to the existing interactive experiment, output and exact Python program.

ID3 includes the supplied revision guide's learning sequence, a live entropy sandbox, feature-split calculations, progressive tree construction, root-to-leaf tracing and the six question patterns plus the Studies exercise. Numeric threshold ties and multiclass entropy are handled explicitly. Calculations use the shown tables; the Competition count mismatch in the profit example is corrected. Exam-session attributions from the reference are not independently authenticated.

Small teaching datasets (document counts, a weather probability network, and 2D/1D clustering) are labelled as illustrations. Real Iris and heart calculations use exported fitted parameters. These examples do not replace or rewrite the verified experiment results.

Learning position and quiz choices are saved only in browser localStorage on the current device. No learner names or accounts are collected.

Validation: all 63 steps rendered in browser checks; entropy extremes/balance, decision-path controls, quiz feedback, numeric threshold ties, and phone-width scrolling were exercised. Additional math checks cover exact gains, K-Means center updates, normalized EM responsibilities, smoothed document scores and Gaussian score agreement.

### Previous-year question studio

The **Previous-year questions** tab contains 32 guides and 194 steps across all
8 experiments. Search by text, year or question ID and filter by experiment and
source. Sources include the question pack, individual AML exam papers, the AML
syllabus and model paper, and the Computing Lab 1 syllabus. Each guide identifies
its source and page.

Experiment 7 includes the five-fold lab task, worked confusion matrices, a
threshold-by-threshold ROC and AUC calculation, and questions on validation and
classifier performance. Guides use the printed data or a labelled illustration.
Each guide starts with basic definitions and includes an exam-ready answer and syllabus textbook references. The evaluation guides include an interactive
memory aid for confusion-matrix formulas. The standalone Colab notebook is
available from Experiment 7’s Python program tab.

`dist/pyq-data.js` stores the transcribed questions and supplied tables.
`dist/pyq-math.js` computes the numerical walkthroughs; `dist/pyq.js` renders them.
Guides provide basics, annotated calculations, visualisations, complete conditional
answers, quizzes, device-local progress, shareable question URLs, a text download
and print styling for the entire selected guide.

Source limitations are part of the solutions: the 2022 customer NB scores both
vanish without smoothing; fruit frequencies use an explicitly selected overlapping
binary-attribute interpretation (the pack's broad inconsistency warning is audited);
Alarm CPT repairs are labelled assumptions; K-Means requires explicit initial
centres and declares its Manhattan/mean-update convention. Missing matrices,
car rows and network figures are not invented. The MACE Marketing example
explicitly reuses the reproduced 2023 employee table and does not claim to recover
the absent internal-paper dataset.

`node scripts/check-pyq.mjs` checks exact products, weighted counts, data-quality
gates, all Alarm correction profiles, 336 distinct K-Means seed combinations,
silhouette calculations, provenance coverage and all guide builders. The normal
`check` script includes this suite as well as the original model and lesson checks.
No dependency installation or build is required.
