"""
Figure for the error analysis: hold-out hosts of class 4 and class 8 with the predictions of the final
Random Forest, in two views (registration age vs host length, number of digits vs host length).
Circles / squares mark the hosts of results/example_pairs.csv (run example_pairs.py first).

Usage:   python error_overlap_figure.py [matches_with_digits.csv] [results/rf_model.joblib]
Output:  results/error_overlap.png
"""
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_utils import SEED, add_rank_features   # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "matches_with_digits.csv")
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "rf_model.joblib")
OUT = os.path.dirname(os.path.abspath(MODEL))
CLASSES = [1, 4, 8]
LABEL_MERGE = {2: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 8, 10: 8}

m = joblib.load(MODEL)
F, cls, w = m["features"], np.array(m["classes"]), np.array(m["decision_weights"])
df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
df["label"] = df["label"].replace(LABEL_MERGE)
df = add_rank_features(df[df["label"].isin(CLASSES)].reset_index(drop=True))
_, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
hold = hold.copy()
hold["pred"] = cls[np.argmax(m["model"].predict_proba(hold[F]) * w, axis=1)]
pairs = pd.read_csv(os.path.join(OUT, "example_pairs.csv"))

rng = np.random.RandomState(SEED)
hold["age_j"] = np.log1p(hold["registration_age_days"]) + rng.normal(0, 0.05, len(hold))
hold["dig_j"] = hold["num_digits"] + rng.normal(0, 0.08, len(hold))
hold["len_j"] = hold["url_length"] + rng.normal(0, 0.3, len(hold))
groups = [((4, 4), "#a9c8ea", 6, "class 4, predicted 4"),
          ((8, 8), "#c0392b", 12, "class 8, predicted 8"),
          ((8, 4), "#f39c12", 12, "class 8, predicted 4")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, x, xlabel in ((axes[0], "age_j", "registration age (days, log1p)"), (axes[1], "dig_j", "number of digits")):
    for (t, p), col, size, lab in groups:
        g = hold[(hold.label == t) & (hold.pred == p)]
        ax.scatter(g[x], g["len_j"], s=size, c=col, alpha=.6, lw=0, label=f"{lab} (n={len(g):,})")
    sel = hold.set_index("url").loc[pairs["url"]].reset_index()
    for role, marker, lab in (("class 8 predicted as 4", "o", "example: class 8 \u2192 4"),
                              ("class 4 predicted as 4", "s", "example: class 4 \u2192 4")):
        urls = pairs.loc[pairs.role == role, "url"]
        s = sel[sel.url.isin(urls)]
        ax.scatter(s[x], s["len_j"], s=140, facecolors="none", edgecolors="black", lw=1.5, marker=marker, label=lab)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("host length")
    ax.set_ylim(0, 60)
    if x == "dig_j":
        ax.set_xlim(-1, 28)
axes[0].legend(loc="upper right", fontsize=8, handles=axes[0].get_legend_handles_labels()[0][:3])
axes[1].legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "error_overlap.png"), dpi=200)
print("saved", os.path.join(OUT, "error_overlap.png"))
