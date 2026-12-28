"""
Comparison with classic baseline classifiers (J48 / C4.5, Naive Bayes, k-NN) next to the two models
of the thesis (logistic regression and Random Forest).

Every model uses exactly the set-up of logreg.py / rf_model.py / rf_ablation.py:
  * same cleaning (duplicate URLs removed, labels merged into 1 / 4 / 8)
  * same stratified 80/20 train / hold-out split (seed 42)
  * all 9 computed features (the starting point of the thesis; the Random Forest ablation in
    rf_ablation.py then reduces the winning model to 7 features)
  * same 5x3 repeated stratified CV on the training part (seed 42) and the same metrics
  * same decision rule (model_utils.py / jury_experiments.ThresholdedModel):
        predicted class = argmax_k  w_k * P(k | x),  w_1 = 1,
    w_4 / w_8 tuned for macro-F1 on inner 3-fold out-of-fold predictions of the training data.
    Every model is also reported with the plain argmax rule, so the effect of the rule is visible.
  * the hold-out part is used once, after all choices are fixed.

Models
  Logistic regression   model_utils.make_pipe (log1p + scaling)                     - thesis model
  Random Forest         200 trees, max_depth 16, min_samples_leaf 5, raw features   - final model
  J48 (C4.5)            scikit-learn has no C4.5; the usual analogue is a decision tree with the
                        information-gain (entropy) criterion. J48's default minNumObj = 2 is used
                        as min_samples_leaf, and the tree is pruned with cost-complexity pruning
                        (ccp_alpha) instead of C4.5's confidence-based pruning. ccp_alpha is chosen
                        by inner 3-fold CV on the training part only (small grid below).
  Naive Bayes           Gaussian Naive Bayes on the same log1p + scaled inputs as the LR
  k-NN (IBk)            k nearest neighbours (distance-weighted) on the same log1p + scaled inputs;
                        k chosen by inner 3-fold CV on the training part only

Usage:
    python baseline_models.py [matches_with_digits.csv] [output_dir]

Outputs (output_dir, default "results"):
    baseline_comparison.csv          one row per model (tuned decision rule): CV mean/sd + hold-out metrics
    baseline_comparison_argmax.csv   the same models with the plain argmax rule
    baseline_grid.csv                inner-CV grids of J48 (ccp_alpha) and k-NN (k)
    baseline_confusion_matrices.csv  hold-out confusion matrix of every row
    baseline_folds.csv               per-fold macro-F1 and class 8 F1 of every row (same 15 folds)
    baseline_output.txt              everything printed to the terminal

Install:
    pip install pandas numpy scikit-learn imbalanced-learn joblib
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED, make_pipe   # noqa: E402
from jury_experiments import CV, SCORING, LABEL_MERGE, CLASSES, ThresholdedModel   # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
FEATURES = ["has_match", "subdomain", "tld_different", "levenshtein_distance", "num_hyphens", "num_digits",
            "registration_age_days", "url_length", "entropy"]
RF_PARAMS = dict(n_estimators=200, max_depth=16, min_samples_leaf=5, random_state=SEED)   # as rf_model.py
CCP_GRID = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
K_GRID = [5, 15, 25, 51]
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(str(s))


def with_clf(clf):
    """Same preprocessing as the logistic regression (log1p + scaling), another classifier."""
    p = make_pipe(FEATURES)
    p.steps[-1] = ("clf", clf)
    return p


def j48(ccp_alpha):
    return DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, ccp_alpha=ccp_alpha, random_state=SEED)


def knn(k):
    return with_clf(KNeighborsClassifier(n_neighbors=k, weights="distance"))


def inner_grid(name, make, grid, X, y, rows):
    """Pick one hyper-parameter by inner 3-fold CV (macro-F1, argmax rule) on the training part only."""
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    best = None
    for v in grid:
        s = cross_val_score(make(v), X, y, cv=cv, scoring="f1_macro", n_jobs=-1).mean()
        rows.append({"model": name, "param": v, "inner_cv_macro_f1": s})
        say(f"  {name:4s} {v:<8g} inner-CV macro-F1 {s:.4f}")
        if best is None or s > best[0]:
            best = (s, v)
    return best[1]


def evaluate(name, model, X_tr, y_tr, X_ho, y_ho, cms, folds):
    t0 = time.time()
    r = cross_validate(model, X_tr, y_tr, cv=CV, scoring=SCORING, n_jobs=-1)
    row = {"model": name}
    for m in SCORING:
        row[f"cv_{m}"] = r["test_" + m].mean()
        row[f"cv_{m}_sd"] = r["test_" + m].std()
    folds[name + " | macro_f1"] = r["test_macro_f1"]
    folds[name + " | f1_c8"] = r["test_f1_c8"]
    fitted = clone(model).fit(X_tr, y_tr)
    pred = fitted.predict(X_ho)
    P, R, F, _ = precision_recall_fscore_support(y_ho, pred, labels=CLASSES, zero_division=0)
    row.update({"ho_accuracy": accuracy_score(y_ho, pred), "ho_macro_f1": f1_score(y_ho, pred, average="macro"),
                "ho_bal_acc": balanced_accuracy_score(y_ho, pred)})
    for i, c in enumerate(CLASSES):
        row.update({f"ho_prec_c{c}": P[i], f"ho_rec_c{c}": R[i], f"ho_f1_c{c}": F[i]})
    w = getattr(fitted, "decision_weights_", None)
    row["decision_weights"] = "/".join(f"{v:.2f}" for v in w) if w is not None else "argmax"
    cm = confusion_matrix(y_ho, pred, labels=CLASSES)
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            cms.append({"model": name, "true": a, "pred": b, "count": int(cm[i, j])})
    say(f"  {name:45s} CV macro-F1 {row['cv_macro_f1']:.4f}±{row['cv_macro_f1_sd']:.4f}  "
        f"CV F1(c8) {row['cv_f1_c8']:.4f}  | hold-out macro-F1 {row['ho_macro_f1']:.4f}  "
        f"F1(c8) {row['ho_f1_c8']:.4f}  ({time.time() - t0:.0f}s)")
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
    df["label"] = df["label"].replace(LABEL_MERGE)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    X_tr, y_tr, X_ho, y_ho = train[FEATURES], train["label"].values, hold[FEATURES], hold["label"].values
    say(f"Rows used: {len(df):,}   train: {len(train):,}   hold-out: {len(hold):,}")
    say(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}\n")

    say("Hyper-parameters (inner 3-fold CV on the training part, macro-F1):")
    grid_rows = []
    alpha = inner_grid("J48", j48, CCP_GRID, X_tr, y_tr, grid_rows)
    k = inner_grid("kNN", knn, K_GRID, X_tr, y_tr, grid_rows)
    pd.DataFrame(grid_rows).to_csv(os.path.join(OUT, "baseline_grid.csv"), index=False)
    say(f"  -> J48 ccp_alpha = {alpha:g}, k-NN k = {k}\n")

    bases = {
        "Logistic regression": with_clf(LogisticRegression(max_iter=3000)),
        "Random Forest": RandomForestClassifier(n_jobs=1, **RF_PARAMS),
        "J48 (C4.5-style decision tree)": j48(alpha),
        "Naive Bayes (Gaussian)": with_clf(GaussianNB()),
        f"k-NN (k = {k})": knn(k),
    }
    cms, tuned, argmax, folds = [], [], [], {}
    say("Tuned decision rule (same rule as the final model):")
    for name, b in bases.items():
        tuned.append(evaluate(name, ThresholdedModel(b), X_tr, y_tr, X_ho, y_ho, cms, folds))
    say("\nPlain argmax rule:")
    for name, b in bases.items():
        argmax.append(evaluate(name + ", argmax", b, X_tr, y_tr, X_ho, y_ho, cms, folds))

    t = pd.DataFrame(tuned).set_index("model").sort_values("cv_macro_f1", ascending=False)
    a = pd.DataFrame(argmax).set_index("model").sort_values("cv_macro_f1", ascending=False)
    t.to_csv(os.path.join(OUT, "baseline_comparison.csv"))
    a.to_csv(os.path.join(OUT, "baseline_comparison_argmax.csv"))
    pd.DataFrame(cms).to_csv(os.path.join(OUT, "baseline_confusion_matrices.csv"), index=False)
    fd = pd.DataFrame(folds)
    fd.to_csv(os.path.join(OUT, "baseline_folds.csv"), index=False)
    rf = fd["Random Forest | macro_f1"]
    t["folds_rf_better_macro_f1"] = [int((rf > fd[n + " | macro_f1"]).sum()) if n != "Random Forest" else None
                                     for n in t.index]
    t.to_csv(os.path.join(OUT, "baseline_comparison.csv"))

    cols = ["cv_macro_f1", "cv_macro_f1_sd", "cv_bal_acc", "cv_f1_c8", "cv_rec_c8", "cv_prec_c8",
            "ho_accuracy", "ho_macro_f1", "ho_bal_acc", "ho_f1_c8", "decision_weights"]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    say("\nSummary, tuned decision rule (sorted by CV macro-F1):")
    say(t[cols].round(4).to_string())
    say("\nSummary, plain argmax rule:")
    say(a[cols[:-1]].round(4).to_string())
    say(f"\nBest model by CV macro-F1: {t.index[0]}")
    say("Folds (of 15) in which the Random Forest has the higher macro-F1:")
    say(t["folds_rf_better_macro_f1"].dropna().astype(int).to_string())
    with open(os.path.join(OUT, "baseline_output.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
