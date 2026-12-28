"""
List the hold-out hosts that the final model misclassifies, and show why.

Uses exactly the same cleaning and 80/20 split (seed 42) as logreg.py, loads the saved
model (results/logreg_model.joblib) and applies the same decision rule:
    level = classes[argmax(P(k | x) * decision_weights)]

For every misclassified host it prints the seven model features, the predicted
probabilities, and how many TRAINING rows have exactly the same seven feature values,
split by their true class. When those identical training rows mostly carry the predicted
class, no model that sees only these features can tell the host apart: the classes
overlap in feature space.

Usage:
    python misclassified.py                       # 10 examples per (true, predicted) pair
    python misclassified.py --n 30                # 30 examples per pair
    python misclassified.py --pair 8 4            # only true 8 predicted as 4 (all of them)
    python misclassified.py --plot                # also save results/overlap_pairplot.png
    python misclassified.py --model results/rf_model.joblib --tag rf   # the final Random Forest
                                                  # -> results/misclassified_holdout_rf.csv, overlap_pairplot_rf.png

Outputs:
    results/misclassified_holdout.csv   every misclassified hold-out host with its features
    results/overlap_pairplot.png        (with --plot) classes 4 and 8, errors highlighted

Install:
    pip install pandas numpy scikit-learn joblib   (seaborn and matplotlib for --plot)
"""
import argparse
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)   # sklearn version notice when unpickling

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
CLASSES = [1, 4, 8]
LABEL_MERGE = {2: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 8, 10: 8}      # same rule as logreg.py
FEATURES = ["has_match", "subdomain", "tld_different", "num_digits",
            "registration_age_days", "url_length", "levenshtein_distance"]   # replaced by the model's own list
SHORT = {"has_match": "match", "subdomain": "sub", "tld_different": "tld_diff", "num_digits": "digits",
         "registration_age_days": "age_days", "url_length": "len", "levenshtein_distance": "lev", "inv_rank": "1/rank"}


def load_data(csv):
    df = pd.read_csv(csv, encoding="utf-8-sig")
    df = df.drop_duplicates(subset="url")
    df["label"] = df["label"].replace(LABEL_MERGE)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    sys.path.insert(0, HERE)
    from model_utils import add_rank_features
    df = add_rank_features(df)
    train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    return df, train.copy(), hold.copy()


def load_model(path, train):
    """Saved model from logreg.py; if it is missing, train it again with the same set-up."""
    if os.path.exists(path):
        m = joblib.load(path)
        global FEATURES
        FEATURES = list(m.get("features", FEATURES))
        return m["model"], np.array(m["classes"]), np.array(m["decision_weights"], dtype=float)
    print(f"{path} not found, training the model again (same set-up as logreg.py) ...")
    sys.path.insert(0, HERE)
    from model_utils import make_pipe
    pipe = make_pipe(FEATURES).fit(train[FEATURES], train["label"].values)
    clf = pipe.named_steps["clf"]
    from sklearn.pipeline import Pipeline
    plain = Pipeline([("pre", pipe.named_steps["pre"]), ("clf", clf.lr_)])
    return plain, np.array(clf.classes_), np.array(clf.decision_weights_)


def profile_key(d):
    return d[FEATURES].astype(str).agg("|".join, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "matches_with_digits.csv"))
    ap.add_argument("--model", default=os.path.join(HERE, "results", "logreg_model.joblib"))
    ap.add_argument("--n", type=int, default=10, help="examples printed per (true, predicted) pair")
    ap.add_argument("--pair", type=int, nargs=2, metavar=("TRUE", "PRED"), help="print all errors of one pair")
    ap.add_argument("--plot", action="store_true", help="save the class 4 / class 8 pair plot")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. rf")
    args = ap.parse_args()
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)

    df, train, hold = load_data(args.csv)
    model, classes, weights = load_model(args.model, train)

    proba = model.predict_proba(hold[FEATURES])
    hold["pred"] = classes[np.argmax(proba * weights, axis=1)]
    for i, c in enumerate(classes):
        hold[f"P{c}"] = proba[:, i].round(3)

    # identical feature profiles in the training part, counted per class
    train["key"] = profile_key(train)
    hold["key"] = profile_key(hold)
    counts = train.groupby(["key", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    same = counts.reindex(hold["key"]).fillna(0).astype(int).values
    for i, c in enumerate(CLASSES):
        hold[f"train_same_{c}"] = same[:, i]

    err = hold[hold["label"] != hold["pred"]].copy()
    def overlap(r):
        if r[[f"train_same_{c}" for c in CLASSES]].sum() == 0:
            return "profile not in training"
        if r[f"train_same_{r['pred']}"] >= r[f"train_same_{r['label']}"]:
            return "identical training rows mostly carry the predicted class"
        return "identical training rows mostly carry the true class"
    err["overlap"] = err.apply(overlap, axis=1)

    # ---------------------------------------------------------------- summary
    acc = (hold["label"] == hold["pred"]).mean()
    print(f"Hold-out rows: {len(hold):,}   correct: {len(hold) - len(err):,}   wrong: {len(err):,}   accuracy: {acc:.4f}\n")
    print("Confusion matrix (rows = true class, columns = predicted class):")
    print(pd.crosstab(hold["label"], hold["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_string(), "\n")

    groups = df.groupby(FEATURES)["label"]
    mixed = groups.transform("nunique") > 1
    majority = groups.transform(lambda s: s.value_counts().index[0])
    print(f"Overlap in the whole cleaned dataset (rows with exactly the same {len(FEATURES)} feature values):")
    print(f"  rows whose profile also occurs with another label: {mixed.sum():,} of {len(df):,} ({mixed.mean():.1%})")
    for c in CLASSES:
        n = (df["label"] == c).sum()
        lost = ((df["label"] == c) & (majority != c)).sum()
        print(f"  class {c}: {lost:,} of {n:,} rows ({lost / n:.1%}) share a profile whose majority label is another class")
    ceiling = (df["label"] == majority).mean()
    print(f"  accuracy if every identical profile got its majority label: {ceiling:.4f} (optimistic upper bound)\n")

    print("Misclassified hold-out hosts, by (true, predicted) class:")
    print(err.groupby(["label", "pred"])["overlap"].value_counts().unstack(fill_value=0).to_string(), "\n")

    # ---------------------------------------------------------------- examples
    cols = ["url"] + FEATURES + ["matched_domain"] + [f"P{c}" for c in classes] + [f"train_same_{c}" for c in CLASSES]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    pairs = [tuple(args.pair)] if args.pair else sorted(err.groupby(["label", "pred"]).groups)
    for t, p in pairs:
        g = err[(err["label"] == t) & (err["pred"] == p)].sort_values(f"P{p}", ascending=False)
        if g.empty:
            continue
        show = g if args.pair else g.head(args.n)
        print(f"=== true class {t}, predicted {p}: {len(g)} hosts (showing {len(show)}) ===")
        print(show[cols].rename(columns=SHORT).to_string(index=False), "\n")

    path = os.path.join(out_dir, f"misclassified_holdout{'_' + args.tag if args.tag else ''}.csv")
    err[cols + ["label", "pred", "overlap"]].to_csv(path, index=False)
    print(f"All {len(err):,} misclassified hosts saved to {path}")

    if args.plot:
        save_pairplot(hold, os.path.join(out_dir, f"overlap_pairplot{'_' + args.tag if args.tag else ''}.png"))


def save_pairplot(hold, path):
    import matplotlib
    matplotlib.use("Agg")
    import seaborn as sns
    h = hold[hold["label"].isin([4, 8])].copy()
    h["group"] = np.select(
        [(h["label"] == 4) & (h["pred"] == 4), (h["label"] == 8) & (h["pred"] == 8),
         (h["label"] == 8) & (h["pred"] == 4), (h["label"] == 4) & (h["pred"] == 8)],
        ["class 4, correct", "class 8, correct", "class 8 predicted as 4", "class 4 predicted as 8"], "other")
    h = h[h["group"] != "other"]
    big = h[h["group"] == "class 4, correct"].sample(n=min(1500, (h["group"] == "class 4, correct").sum()), random_state=SEED)
    h = pd.concat([big, h[h["group"] != "class 4, correct"]])
    rng = np.random.default_rng(SEED)
    plot = pd.DataFrame({
        "log1p(registration_age_days)": np.log1p(h["registration_age_days"]),
        "url_length": h["url_length"] + rng.uniform(-0.3, 0.3, len(h)),
        "num_digits": h["num_digits"] + rng.uniform(-0.2, 0.2, len(h)),
        "levenshtein_distance": h["levenshtein_distance"] + rng.uniform(-0.15, 0.15, len(h)),
        "group": h["group"].values,
    })
    order = ["class 4, correct", "class 8, correct", "class 8 predicted as 4", "class 4 predicted as 8"]
    palette = {"class 4, correct": "#9ecae1", "class 8, correct": "#d62728",
               "class 8 predicted as 4": "#ff7f0e", "class 4 predicted as 8": "#2ca02c"}
    g = sns.pairplot(plot, hue="group", hue_order=order, palette=palette, corner=True,
                     plot_kws={"s": 8, "alpha": 0.5, "linewidth": 0}, diag_kind="kde",
                     diag_kws={"common_norm": False}, height=2.0)
    g.savefig(path, dpi=150)
    print(f"Pair plot saved to {path}")


if __name__ == "__main__":
    main()
