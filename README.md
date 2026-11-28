# Healthcare ML Prediction

Educational portfolio project inspired by AI in Healthcare coursework. It uses the Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn to evaluate a logistic regression classifier. Not a clinical tool.

## Method

Stratified 75/25 train/test split (seed 42), training-only feature scaling and logistic regression. Positive class is malignant. Evaluation includes ROC-AUC, balanced accuracy, confusion matrix and standardized model coefficients.

## Run

```bash
pip install -r requirements.txt
python model.py
python -m pytest -q
```

## Local experiment

A local run returned ROC-AUC 0.9977 and balanced accuracy 0.9850 on 143 held-out examples. Confusion matrix (benign, malignant): [[89, 1], [1, 52]]. One automated smoke test passed. Results may vary with dependency versions.

## Limitations

Single historical dataset and split; no external validation, calibration, subgroup fairness assessment or clinical workflow testing. Coefficients describe associations, not causal effects. These results do not establish clinical utility. No patient data should be uploaded.

Independent AI-assisted educational project, not an original submitted course assignment.
