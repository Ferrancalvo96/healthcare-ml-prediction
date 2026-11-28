import json
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix


def evaluate():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(data.data, 1-data.target, test_size=0.25, stratify=data.target, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    coefficients = model[-1].coef_[0]
    return {"test_size": len(y_test), "roc_auc": float(roc_auc_score(y_test, scores)), "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)), "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1]).tolist(), "top_coefficients": sorted(zip(data.feature_names.tolist(), coefficients.tolist()), key=lambda pair: abs(pair[1]), reverse=True)[:5]}


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2))
