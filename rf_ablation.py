"""
Ablation study for the Random Forest, the model selected by baseline_models.py.

Same folds, metrics and decision rule as baseline_models.py (5x3 repeated stratified CV on the
training part, seed 42; predicted class = argmax_k w_k * P(k | x), w tuned on inner 3-fold CV).

Rows
  RF, all 9 features                  the forest as compared in baseline_models.py (reference)
  RF - <feature>                      the same forest without one of the 9 features (leave-one-out)
  RF (8) - <feature>                  second step of the backward elimination: leave-one-out on the
                                      8 features left after removing entropy (the only feature whose
                                      removal does not lower the 9-feature score); removing
                                      num_hyphens here gives the selected 7-feature set
  RF (7) - <feature>                  leave-one-out on the selected set, to check that each of the
                                      remaining features is still needed
  RF (7) + 1/rank, + 1/log1p(rank)    popularity of the matched domain added to the selected set
                                      (same two transformations as ablation_logreg.py); 1/rank gives
                                      the higher CV macro-F1 and is part of the final model
                                      (model_utils.FINAL_FEATURES, rf_model.py)

Usage:   python rf_ablation.py [matches_with_digits.csv] [output_dir]
Outputs: rf_ablation.csv          mean / sd of every metric, the reference row of each set-up (the
                                  9-feature RF, or the selected 7-feature RF for the rows built on it),
                                  the delta to that reference and the number of folds (of 15) in
                                  which the set-up beats it
         rf_ablation_folds.csv    per-fold macro-F1 and class 8 F1 of every row (same 15 folds)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED, add_rank_features   # noqa: E402
from jury_experiments import CV, SCORING, LABEL_MERGE, CLASSES, ThresholdedModel   # noqa: E402

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
F9 = ["has_match", "subdomain", "tld_different", "levenshtein_distance", "num_hyphens", "num_digits",
      "registration_age_days", "url_length", "entropy"]
DROPPED = ["entropy", "num_hyphens"]
# same column order as rf_model.py, so the selected set reproduces the final model exactly
F7 = ["has_match", "subdomain", "tld_different", "num_digits", "registration_age_days", "url_length",
      "levenshtein_distance"]
assert sorted(F7) == sorted(f for f in F9 if f not in DROPPED)
REF = "RF, all 9 features"


def rf():
    return ThresholdedModel(RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=5,
                                                   random_state=SEED, n_jobs=1))


df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
df["label"] = df["label"].replace(LABEL_MERGE)
df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
df = add_rank_features(df)
train, _ = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
y = train["label"].values

S8 = "RF - entropy"
F8 = [g for g in F9 if g != "entropy"]
SEL = "RF - entropy - num_hyphens (7 features, selected)"
runs = {REF: (F9, None)}
for f in F9:
    runs[f"RF - {f}"] = ([g for g in F9 if g != f], REF)
for f in F8:
    if f == "num_hyphens":
        runs[SEL] = (F7, S8)
    else:
        runs[f"RF (8 features) - {f}"] = ([g for g in F8 if g != f], S8)
for f in F7:
    runs[f"RF (7 features) - {f}"] = ([g for g in F7 if g != f], SEL)
runs["RF (7 features) + 1/rank"] = (F7 + ["inv_rank"], SEL)
runs["RF (7 features) + 1/log1p(rank)"] = (F7 + ["inv_log_rank"], SEL)

rows, folds = [], {}
for name, (feats, ref) in runs.items():
    r = cross_validate(rf(), train[feats], y, cv=CV, scoring=SCORING, n_jobs=-1)
    row = {"setup": name, "n_features": len(feats), "reference": ref or ""}
    for m in SCORING:
        row[m] = r["test_" + m].mean()
        row[m + "_sd"] = r["test_" + m].std()
    folds[name + " | macro_f1"] = r["test_macro_f1"]
    folds[name + " | f1_c8"] = r["test_f1_c8"]
    rows.append(row)
    print(f"{name:52s} macro-F1 {row['macro_f1']:.4f}±{row['macro_f1_sd']:.4f}  F1(c8) {row['f1_c8']:.4f}  "
          f"rec(c8) {row['rec_c8']:.4f}", flush=True)

t = pd.DataFrame(rows).set_index("setup")
fd = pd.DataFrame(folds)
for name, (_, ref) in runs.items():
    if ref is None:
        continue
    for m in ["macro_f1", "f1_c8", "rec_c8"]:
        t.loc[name, "delta_" + m] = t.loc[name, m] - t.loc[ref, m]
    for m in ["macro_f1", "f1_c8"]:
        t.loc[name, f"folds_better_than_ref_{m}"] = int((fd[f"{name} | {m}"] > fd[f"{ref} | {m}"]).sum())
os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "rf_ablation.csv"))
fd.to_csv(os.path.join(OUT, "rf_ablation_folds.csv"), index=False)
pd.set_option("display.width", 250)
print(t[["n_features", "macro_f1", "delta_macro_f1", "f1_c8", "delta_f1_c8", "delta_rec_c8",
         "folds_better_than_ref_macro_f1"]].round(4).to_string())
