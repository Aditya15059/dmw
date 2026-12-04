# DMW Practical Experiments

Only the experiments requested from the supplied practical manual are included: Labs 03, 04, 06 and 07.

| Lab | Experiment | Contents |
|---|---|---|
| 03 | Apriori – Milk, Bread, Butter and Eggs transactions | code.py, theory.txt, transactions.csv |
| 04 | Apriori – Mobile accessories transactions | code.py, theory.txt, transactions.csv |
| 06 | K-Means – Mall Customer Segmentation | code.py, theory.txt, Mall_Customers.csv |
| 07 | Classification evaluation – Confusion Matrix and ROC Curve, Breast Cancer Wisconsin dataset | code.py, theory.txt |

Install dependencies:
```bash
python -m pip install pandas mlxtend scikit-learn matplotlib
```

Run `python code.py` from the relevant experiment folder.

Lab 06 CSV is a 30-row practice subset, not the complete Kaggle/UCI dataset. Lab 07 uses scikit-learn's built-in Breast Cancer Wisconsin Diagnostic dataset, so no separate CSV is required.
