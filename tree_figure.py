"""
Illustration for the model comparison: one shallow decision tree (depth 4) trained on the nine features
of the training part (same cleaning and 80/20 split as baseline_models.py). The tree is not one of the
compared models; it only shows the kind of conditional rule that tree models can learn and a linear
model cannot.

Usage:   python tree_figure.py [matches_with_digits.csv] [output_dir]
Outputs: decision_tree_9f.txt        the whole tree as text rules (class shares per leaf)
         decision_tree_9f_top3.png   first three levels (the figure used in the thesis)
"""
import os
import sys

import matplotlib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import SEED   # noqa: E402
from jury_experiments import LABEL_MERGE, CLASSES   # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
F9 = ["has_match", "subdomain", "tld_different", "levenshtein_distance", "num_hyphens", "num_digits",
      "registration_age_days", "url_length", "entropy"]
SHORT = {"has_match": "match", "subdomain": "subdomain", "tld_different": "tld_diff", "levenshtein_distance": "lev",
         "num_hyphens": "hyphens", "num_digits": "digits", "registration_age_days": "age_days",
         "url_length": "length", "entropy": "entropy"}

df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
df["label"] = df["label"].replace(LABEL_MERGE)
df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
train, _ = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
tree = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(train[F9], train["label"].values)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "decision_tree_9f.txt"), "w") as fh:
    fh.write(export_text(tree, feature_names=F9, decimals=1, show_weights=True))
fig, ax = plt.subplots(figsize=(14, 5.4))
plot_tree(tree, max_depth=3, feature_names=[SHORT[f] for f in F9], class_names=["1", "4", "8"], filled=True,
          rounded=True, impurity=False, proportion=True, precision=2, fontsize=8, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "decision_tree_9f_top3.png"), dpi=200)
plt.close(fig)
print(open(os.path.join(OUT, "decision_tree_9f.txt")).read())
