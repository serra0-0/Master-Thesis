"""
Settings of the Random Forest used in baseline_models.py, rf_ablation.py and rf_model.py.

Small grid on the training part only (3-fold CV, seed 42), with all 9 computed features. Each set-up is
scored by its macro-F1 with the tuned decision weights (same (w_4, w_8) grid as model_utils.py).

Usage:   python rf_grid.py [matches_with_digits.csv] [output_dir]
Output:  rf_grid.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED, macro_f1_fast, tune_weights   # noqa: E402
from jury_experiments import LABEL_MERGE, CLASSES   # noqa: E402

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
F9 = ["has_match", "subdomain", "tld_different", "levenshtein_distance", "num_hyphens", "num_digits",
      "registration_age_days", "url_length", "entropy"]

df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
df["label"] = df["label"].replace(LABEL_MERGE)
df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
train, _ = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
X, y, cls = train[F9], train["label"].values, np.array(CLASSES)

inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
rows = []
for depth in [8, 16, None]:
    for leaf in [1, 5, 20]:
        rf = RandomForestClassifier(n_estimators=200, max_depth=depth, min_samples_leaf=leaf,
                                    random_state=SEED, n_jobs=-1)
        oof = cross_val_predict(rf, X, y, cv=inner, method="predict_proba")
        w = tune_weights(oof, y, cls)
        rows.append({"max_depth": "None" if depth is None else depth, "min_samples_leaf": leaf,
                     "macro_f1_argmax": macro_f1_fast(y, cls[oof.argmax(1)], cls),
                     "macro_f1_tuned": macro_f1_fast(y, cls[np.argmax(oof * w, 1)], cls),
                     "w4": w[1], "w8": w[2]})
        print(rows[-1], flush=True)
g = pd.DataFrame(rows)
os.makedirs(OUT, exist_ok=True)
g.to_csv(os.path.join(OUT, "rf_grid.csv"), index=False)
print(g.sort_values("macro_f1_tuned", ascending=False).round(4).to_string(index=False))
