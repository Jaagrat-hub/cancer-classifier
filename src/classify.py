"""Compare three classifiers on the Breast Cancer Wisconsin (Diagnostic) dataset.

Question: how well can simple measurements of a cell sample predict whether a
tumour is malignant, and which model should we trust?  In this setting a missed
malignant case (false negative) is worse than a false alarm, so we report recall
for the malignant class as well as accuracy.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def load_data():
    data = load_breast_cancer()
    # In this dataset 0 = malignant, 1 = benign. Flip so 1 = malignant (the case we care about).
    y = 1 - data.target
    return data.data, y, list(data.feature_names)


def build_models():
    return {
        "baseline (always majority class)": DummyClassifier(strategy="most_frequent"),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "gradient boosting": GradientBoostingClassifier(random_state=SEED),
    }


def run():
    X, y, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}
    for name, model in build_models().items():
        cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        results[name] = {
            "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv_accuracy_std": round(float(cv_acc.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "test_malignant_recall": round(float(recall_score(y_test, pred)), 4),
            "false_negatives": int(fn),
            "false_positives": int(fp),
        }
    return results, len(y), int(y.sum()), len(y_test)


if __name__ == "__main__":
    results, n, n_mal, n_test = run()
    print(f"{n} samples, {n_mal} malignant ({n_mal / n:.1%}); test set = {n_test} samples\n")
    print(f"{'model':36s} {'CV acc':>14s} {'test acc':>9s} {'recall':>7s} {'FN':>3s} {'FP':>3s}")
    for name, r in results.items():
        cv = f"{r['cv_accuracy_mean']:.3f}+/-{r['cv_accuracy_std']:.3f}"
        print(f"{name:36s} {cv:>14s} {r['test_accuracy']:>9.3f} {r['test_malignant_recall']:>7.3f} "
              f"{r['false_negatives']:>3d} {r['false_positives']:>3d}")
    out = Path(__file__).resolve().parent.parent / "results" / "results.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
