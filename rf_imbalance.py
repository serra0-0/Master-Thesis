"""
Class imbalance for the final Random Forest: the tuned decision rule compared with the usual alternatives.

Same cleaning, 80/20 split, final features (model_utils.FINAL_FEATURES), 5x3 folds and metrics as
rf_model.py. Only the data a model is fitted on is resampled (the fitting rows of each CV split, or the
whole training part before the hold-out evaluation); scored folds and the hold-out are never resampled.

Set-ups
  no sampling + tuned decision weights   (the final model)
  no sampling, argmax
  class weights ("balanced_subsample")
  random undersampling / random oversampling / SMOTE-NC to equal classes (binary features kept binary)
Sampled and class-weighted models use the plain argmax rule, because the sampling itself shifts the decision.

Usage:   python rf_imbalance.py [matches_with_digits.csv] [output_dir]
Output:  rf_imbalance.csv, rf_imbalance_confusion_matrices.csv, rf_imbalance_output.txt
"""
import os
import sys
import warnings

import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED, FINAL_FEATURES, add_rank_features   # noqa: E402
from jury_experiments import CLASSES, LABEL_MERGE, ThresholdedModel, evaluate, LOG   # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
F = FINAL_FEATURES
RF_PARAMS = dict(n_estimators=200, max_depth=16, min_samples_leaf=5, random_state=SEED, n_jobs=1)
BIN_IDX = [F.index(f) for f in ("has_match", "subdomain", "tld_different")]


def rf(sampler=None, **kw):
    steps = ([("smp", sampler)] if sampler is not None else []) + [("clf", RandomForestClassifier(**RF_PARAMS, **kw))]
    return ImbPipeline(steps)


def main():
    df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
    df["label"] = df["label"].replace(LABEL_MERGE)
    df = add_rank_features(df[df["label"].isin(CLASSES)].reset_index(drop=True))
    train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    X_tr, y_tr, X_ho, y_ho = train[F], train["label"].values, hold[F], hold["label"].values
    setups = [
        ("No sampling, tuned decision weights", ThresholdedModel(RandomForestClassifier(**RF_PARAMS))),
        ("No sampling, argmax", rf()),
        ("Class weights (balanced_subsample)", rf(class_weight="balanced_subsample")),
        ("Random undersampling", rf(RandomUnderSampler(random_state=SEED))),
        ("Random oversampling", rf(RandomOverSampler(random_state=SEED))),
        ("SMOTE-NC", rf(SMOTENC(categorical_features=BIN_IDX, random_state=SEED))),
    ]
    cms, rows = [], []
    for name, est in setups:
        r, _ = evaluate(name, est, X_tr, y_tr, X_ho, y_ho, cms)
        rows.append(r)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).set_index("setup").to_csv(os.path.join(OUT, "rf_imbalance.csv"))
    pd.DataFrame(cms).to_csv(os.path.join(OUT, "rf_imbalance_confusion_matrices.csv"), index=False)
    with open(os.path.join(OUT, "rf_imbalance_output.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
