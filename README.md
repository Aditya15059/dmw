# Data Mining & Warehousing – Practical Experiments

This repository contains only the experiments requested from the DMW lab manual: **3, 4, 6 and 7**.

## Folder structure

- `Lab-03-Data-Preprocessing/` – theory, Python program and input CSV
- `Lab-04-Apriori-Association-Rules/` – theory, Python program and transaction CSV
- `Lab-06-KMeans-Clustering/` – theory and Python program (sample data is generated reproducibly by scikit-learn)
- `Lab-07-Confusion-Matrix-ROC/` – theory and Python program (dataset is loaded from scikit-learn)

## Setup

Use Python 3. Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn mlxtend
```

Run each program from its own folder so relative CSV paths work:

```bash
python code.py
```

Labs 6 and 7 use reproducible / built-in datasets, so separate CSV files are not required. Labs 3 and 4 read the included CSV files.
