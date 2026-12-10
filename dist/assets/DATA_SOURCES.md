# Dataset provenance

Prepared on 13 November 2026 for the eight Computing Lab 1 experiments. Reference CSVs came from the supplied Colab companion or its recorded download URL.

| File | Origin and preparation |
| --- | --- |
| `weather.csv` | Transcribed the 14 Play Tennis examples from the supplied ID3 program. Original `id`, `outlook`, `temperature`, `humidity`, `windy`, `play` schema retained. |
| `iris.csv` | Exported `sklearn.datasets.load_iris(as_frame=True)` in scikit-learn 1.7.2: 150 observations, four features, final `species` label. No synthetic observations. |
| `iris_cv.csv` | Experiments 5–7 use the 150 rows from the supplied Colab companion. Row order, decimal measurement headers and the `variety` label are preserved. Download as `iris.csv` for Colab. |
| `naiv.csv` | Experiment 2 uses the complete 995-row diabetes CSV from the supplied Colab reference, with `glucose` and `bloodpressure` as inputs and `diabetes` (0 or 1) as the target. The row order and split reproduce the printable lab record. |
| `marks.csv` | Three example marks for the browser’s optional Colab practice exercise. |
| `wine.csv` | Exported `sklearn.datasets.load_wine(as_frame=True)` in scikit-learn 1.7.2: 178 observations, 13 features, final `class` label. Labels are `class_0`, `class_1`, `class_2`. |
| `processed.cleveland.data` | Original 303-row processed Cleveland member of the official UCI Heart Disease ZIP. Headerless, with original diagnosis codes 0 through 4 and missing-value markers retained. |
| `heart.csv` | Experiment 4 uses the 289 recoded rows in the supplied Colab companion, with the binary `output` label and the `trtbps`, `thalachh`, `exng`, `slp`, `caa` and `thall` headers. |
| `spam.csv` | Experiment 3 uses the 5,572-row Latin-1 Kaggle SMS version linked by the supplied Colab companion. The record’s program uses only `v1` and `v2`. |
| `SMS_original_readme.txt` | Original attribution and usage text from the UCI SMS ZIP, with original byte encoding retained. |
| `diabetes.csv` | Experiment 8 uses the 768 Pima rows embedded in the supplied Colab companion. The eight feature columns and binary `Outcome` label keep their original names and order. |

Official download URLs:

- [Heart Disease archive](https://archive.ics.uci.edu/static/public/45/heart+disease.zip).
- [Reference SMS CSV](https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv).
- [SMS Spam Collection archive](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip).
- [scikit-learn toy dataset documentation](https://scikit-learn.org/stable/datasets/toy_dataset.html).

Attribution:

- Heart Disease: Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1988). *Heart Disease*. UCI Machine Learning Repository. [DOI: 10.24432/C52P4X](https://doi.org/10.24432/C52P4X).
- SMS Spam Collection: Almeida, T., and Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). Associated paper: Almeida, T. A., Gomez Hidalgo, J. M., and Yamakami, A., *Contributions to the Study of SMS Spam Filtering: New Collection and Results*, ACM DocEng 2011.
- Iris: Fisher, R. A. (1936), *The use of multiple measurements in taxonomic problems*. Dataset also distributed by UCI and scikit-learn.
- Wine: Forina, M. et al., Institute of Pharmaceutical and Food Analysis and Technologies, Genoa; dataset distributed by UCI and scikit-learn.

The UCI Heart Disease and SMS dataset pages list CC BY 4.0. Keep these credits and the original SMS readme with redistributed data. See the official dataset pages for full metadata and terms.

`manifest.json` records row counts and SHA-256 checksums of the files used in the supplied test run. The CSVs are separate from the PDFs; observed model results should not be assumed to match a different CSV shown only in a screenshot.
