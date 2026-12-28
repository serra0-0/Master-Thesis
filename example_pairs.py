"""
Five hold-out hosts of class 8 that the final Random Forest predicts as class 4, each paired with a
class 4 host that is correctly predicted as class 4 and has the same (or the nearest) feature values
(the features of the saved model).  The pairs show that the error comes from the features, not from the classifier: inside each
pair the model receives (almost) the same input, so it cannot give two different answers.

Selection (fixed seed 42, reproducible):
  * class 8 -> 4 errors of the final model, bare IP addresses left out, at most one per registered
    domain, whose exact feature vector also occurs in the training part (where it is mostly class 4);
    five are drawn at random from the 30 with the highest P(4)
  * for each, the correctly classified class 4 hold-out host with the same feature vector
    (nearest one in standardised feature space if none is identical), again one per registered domain

Usage:   python example_pairs.py [matches_with_digits.csv] [results/rf_model.joblib]
Outputs: results/example_pairs.csv   the ten hosts with features, probabilities and training counts
         results/review_sheet_10.xlsx blind sheet (host names only, random order) for a human rater
         results/review_key_10.csv    key for the sheet (dataset label, model prediction)
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from label_review import registered_domain, is_ip, write_sheet   # noqa: E402
from model_utils import add_rank_features   # noqa: E402

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "matches_with_digits.csv")
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "rf_model.joblib")
OUT = os.path.join(os.path.dirname(os.path.abspath(MODEL)))
SEED = 42
CLASSES = [1, 4, 8]
LABEL_MERGE = {2: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 8, 10: 8}

m = joblib.load(MODEL)
F, cls, w = m["features"], np.array(m["classes"]), np.array(m["decision_weights"])
df = pd.read_csv(CSV, encoding="utf-8-sig").drop_duplicates(subset="url")
df["label"] = df["label"].replace(LABEL_MERGE)
df = add_rank_features(df[df["label"].isin(CLASSES)].reset_index(drop=True))
train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
hold = hold.copy()
P = m["model"].predict_proba(hold[F])
hold["pred"] = cls[np.argmax(P * w, axis=1)]
hold[["P1", "P4", "P8"]] = P.round(3)
hold["reg_domain"] = hold["url"].map(registered_domain)
key = lambda d: d[F].astype(str).agg("|".join, axis=1)   # noqa: E731
hold["key"] = key(hold)
counts = train.assign(key=key(train)).groupby(["key", "label"]).size().unstack(fill_value=0) \
    .reindex(columns=CLASSES, fill_value=0)
same = counts.reindex(hold["key"]).fillna(0).astype(int).values
for i, c in enumerate(CLASSES):
    hold[f"train_same_{c}"] = same[:, i]

err = hold[(hold.label == 8) & (hold.pred == 4) & ~hold.url.map(is_ip) & (hold.train_same_4 > hold.train_same_8)]
err = err.sort_values("P4", ascending=False).drop_duplicates("reg_domain").head(30)
pick = err.iloc[np.random.RandomState(SEED).choice(len(err), 5, replace=False)]

ok4 = hold[(hold.label == 4) & (hold.pred == 4) & ~hold.url.map(is_ip)].copy()
mu, sd = hold[F].mean(), hold[F].std().replace(0, 1)
rows, used = [], set()
for k, (_, e) in enumerate(pick.iterrows(), 1):
    cand = ok4[~ok4.reg_domain.isin(used | {e.reg_domain})]
    dist = (((cand[F] - e[F]) / sd) ** 2).sum(axis=1)
    best = cand.loc[dist.sort_values(kind="stable").index[0]]
    used.add(best.reg_domain)
    for r, role in ((e, "class 8 predicted as 4"), (best, "class 4 predicted as 4")):
        rows.append({"pair": k, "role": role, "url": r.url, "label": int(r.label), "pred": int(r.pred),
                     **{f: r[f] for f in F}, "P1": r.P1, "P4": r.P4, "P8": r.P8,
                     "train_same_1": r.train_same_1, "train_same_4": r.train_same_4, "train_same_8": r.train_same_8,
                     "identical_features": bool((r[F].values == e[F].values).all())})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "example_pairs.csv"), index=False)
pd.set_option("display.width", 250)
print(out.drop(columns=["P1"]).to_string(index=False))

# blind review sheet for a human rater (same format as label_review.py)
sheet = out.sample(frac=1, random_state=SEED).reset_index(drop=True)
sheet["item"] = np.arange(1, len(sheet) + 1)
write_sheet(sheet, os.path.join(OUT, "review_sheet_10.xlsx"))
sheet[["item", "url", "pair", "role", "label", "pred", "P4", "P8"]].rename(
    columns={"label": "dataset_label", "pred": "model_pred"}).to_csv(os.path.join(OUT, "review_key_10.csv"), index=False)
