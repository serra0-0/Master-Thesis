"""
Final model of the thesis: Random Forest with the tuned decision rule.

Same set-up as baseline_models.py and rf_ablation.py:
  * duplicate URLs removed, rare labels merged into 1 / 4 / 8
  * the same stratified 80/20 train / hold-out split (seed 42)
  * the final feature set chosen by rf_ablation.py (model_utils.FINAL_FEATURES): the seven features left by
    the backward elimination plus the popularity of the matched domain (inv_rank = 1/rank)
  * Random Forest, 200 trees, max_depth = 16, min_samples_leaf = 5 (small grid, inner 3-fold CV on the
    training part only); raw feature values, no scaling
  * the decision rule of model_utils.py:
        predicted class = argmax_k  w_k * P(k | x),  w_1 = 1
    w_4 and w_8 tuned for macro-F1 on inner 3-fold out-of-fold predictions of the training data
  * checked with the same 5x3 cross-validation as the ablation, then fitted on the whole
    training part and evaluated once on the untouched hold-out part

Usage:
    python rf_model.py [matches_with_digits.csv] [output_dir]

Outputs (output_dir, default "results"):
    rf_model.joblib               dict {"model": RandomForestClassifier (input: raw feature values by column
                                  name), "features", "classes", "decision_weights"} - same format as
                                  logreg_model.joblib, so app.py and misclassified.py can load either
                                  level = classes[argmax(model.predict_proba(X[features]) * decision_weights)]
                                  + "age_fallback": training-median ages app.py uses when a lookup fails
    rf_holdout_metrics.csv        per-class precision / recall / F1 on the hold-out part
    rf_confusion_matrix.csv       hold-out confusion matrix
    rf_cv_metrics.csv             CV mean and sd of every metric
    rf_feature_importance.csv     impurity importance of the fitted forest and permutation importance
                                  on the hold-out part (macro-F1 drop, 10 repeats)
    rf_output.txt                 everything printed to the terminal

Install:
    pip install pandas numpy scikit-learn imbalanced-learn joblib
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_validate, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED, FINAL_FEATURES, add_rank_features   # noqa: E402
from jury_experiments import CV, SCORING, ThresholdedModel   # noqa: E402  (same folds, metrics and decision rule)

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
CLASSES = [1, 4, 8]
LABEL_MERGE = {2: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 8, 10: 8}
FEATURES = FINAL_FEATURES
RF_PARAMS = dict(n_estimators=200, max_depth=16, min_samples_leaf=5, random_state=SEED)
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def make_model(n_jobs=1):
    return ThresholdedModel(RandomForestClassifier(n_jobs=n_jobs, **RF_PARAMS))


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
    df["label"] = df["label"].replace(LABEL_MERGE)
    df = add_rank_features(df[df["label"].isin(CLASSES)].reset_index(drop=True))
    train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    X_tr, y_tr, X_ho, y_ho = train[FEATURES], train["label"].values, hold[FEATURES], hold["label"].values
    say(f"Rows used: {len(df):,}   train: {len(train):,}   hold-out: {len(hold):,}")
    say(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
    say(f"Random Forest: {RF_PARAMS}\n")

    r = cross_validate(make_model(), X_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=-1)
    say("Cross-validation on the training part (5x3 folds, mean +- sd):")
    rows = []
    for m in SCORING:
        say(f"  {m:9s} {r['test_' + m].mean():.4f} +- {r['test_' + m].std():.4f}")
        rows.append({"metric": m, "mean": r["test_" + m].mean(), "sd": r["test_" + m].std()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "rf_cv_metrics.csv"), index=False)
    say()

    model = make_model(n_jobs=-1).fit(X_tr, y_tr)
    w = model.decision_weights_
    say(f"Tuned decision weights (class 1 / 4 / 8): {w[0]:.2f} / {w[1]:.2f} / {w[2]:.2f}\n")
    pred = model.predict(X_ho)
    say("Hold-out evaluation (one evaluation, model fitted on the whole training part):")
    say(f"  macro_f1  {f1_score(y_ho, pred, average='macro'):.4f}")
    say(f"  bal_acc   {balanced_accuracy_score(y_ho, pred):.4f}")
    say(f"  accuracy  {(pred == y_ho).mean():.4f}\n")
    say(classification_report(y_ho, pred, labels=CLASSES, digits=4, zero_division=0))
    cm = pd.DataFrame(confusion_matrix(y_ho, pred, labels=CLASSES),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    say("Confusion matrix:")
    say(cm.to_string())
    p, rc, f, n = precision_recall_fscore_support(y_ho, pred, labels=CLASSES, zero_division=0)
    pd.DataFrame({"class": CLASSES, "precision": p, "recall": rc, "f1": f, "support": n}).to_csv(
        os.path.join(OUT, "rf_holdout_metrics.csv"), index=False)
    cm.to_csv(os.path.join(OUT, "rf_confusion_matrix.csv"))
    imp = pd.DataFrame({"impurity_importance": model.model_.feature_importances_}, index=FEATURES)
    # permutation importance on the hold-out part: drop in macro-F1 (decision rule included), 10 repeats
    perm = permutation_importance(model, X_ho, y_ho, scoring=SCORING["macro_f1"], n_repeats=10,
                                  random_state=SEED, n_jobs=-1)
    imp["perm_macro_f1_drop"] = perm.importances_mean
    imp["perm_macro_f1_drop_sd"] = perm.importances_std
    imp = imp.sort_values("impurity_importance", ascending=False)
    imp.to_csv(os.path.join(OUT, "rf_feature_importance.csv"))
    say("\nImpurity importance (training) and permutation importance (hold-out, macro-F1 drop):\n"
        + imp.round(4).to_string())

    # Registration age to use when the live lookup fails for a host without a subdomain (app.py).
    # In the dataset such hosts always have a real age (0 occurs only for subdomains), so 0 would be an
    # input the forest never saw; the median age of the matching group in the training part is used instead.
    nosub = train[train["subdomain"] == 0]
    is_ip = nosub["url"].str.replace(".", "", regex=False).str.isdigit()
    exact = (nosub.has_match == 1) & (nosub.levenshtein_distance == 0) & (nosub.tld_different == 0)
    lookalike = (nosub.has_match == 1) & ~exact
    age_fallback = {"ip": float(nosub.loc[is_ip, "registration_age_days"].median()),
                    "exact_match": float(nosub.loc[~is_ip & exact, "registration_age_days"].median()),
                    "lookalike": float(nosub.loc[~is_ip & lookalike, "registration_age_days"].median()),
                    "no_match": float(nosub.loc[~is_ip & (nosub.has_match == 0), "registration_age_days"].median())}
    say(f"\nAge fallback for failed lookups (training medians, hosts without subdomain): {age_fallback}")

    forest = model.model_
    forest.set_params(n_jobs=1)
    path = os.path.join(OUT, "rf_model.joblib")
    joblib.dump({"model": forest, "features": FEATURES, "classes": [int(c) for c in model.classes_],
                 "decision_weights": [float(v) for v in w], "model_name": "Random Forest",
                 "age_fallback": age_fallback}, path, compress=3)
    say(f"\nModel saved to {path}")
    with open(os.path.join(OUT, "rf_output.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
