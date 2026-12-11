# Breast Cancer Classifier: comparing models honestly (Python, scikit-learn)

**Question:** how well can 30 measurements of a cell sample predict whether a tumour is malignant, and which model should be trusted?

**Data:** Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn. 569 samples, 212 malignant (37.3%).

## Method
- Stratified 75/25 train/test split (143 test samples), fixed random seed.
- Compared a majority-class baseline, logistic regression (with scaling), random forest and gradient boosting.
- 5-fold cross-validation on the training set, then one evaluation on the held-out test set.
- Because a missed malignant case is worse than a false alarm, I report **recall for the malignant class**, false negatives and false positives, not just accuracy.

## Results (test set, 143 samples)
| Model | CV accuracy | Test accuracy | Malignant recall | Missed (FN) | False alarms (FP) |
|---|---|---|---|---|---|
| Baseline (always benign) | 0.627 | 0.629 | 0.000 | 53 | 0 |
| Logistic regression | 0.972 | 0.965 | 0.924 | 4 | 1 |
| Random forest | 0.962 | 0.958 | 0.887 | 6 | 0 |
| Gradient boosting | 0.951 | 0.965 | 0.906 | 5 | 0 |

Logistic regression was the best overall: 96.5% test accuracy against a 62.9% baseline, with the fewest missed malignant cases (4 of 53).

## Limits (please read)
- The test set is small (143), so one extra mistake moves accuracy by about 0.7 percentage points; differences between the models are within noise.
- Even the best model missed 4 malignant cases. This is a learning project and **must not be used for any medical decision**.
- The dataset is a clean, well-studied benchmark, not messy real-world clinical data.

## Run
```
pip install -r requirements.txt
python src/classify.py
python -m pytest -q src
```
