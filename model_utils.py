"""
Shared model definition for ablation_logreg.py and logreg.py.

Model = unweighted logistic regression + a tuned decision rule.
Plain logistic regression almost never predicts the minority class 8. Instead of
re-weighting the training loss (class_weight="balanced", which costs a lot of precision),
the model is trained unweighted and the predicted class is

        argmax_k  w_k * P(class k | x)        with w_1 = 1

The weights w_4 and w_8 are tuned to maximise macro-F1 on out-of-fold predictions
of the TRAINING data only (inner 3-fold CV), so no test / hold-out data is used to tune them.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
BINARY = ["has_match", "subdomain", "tld_different"]
LOG_SCALE = ["num_hyphens", "num_digits", "registration_age_days", "url_length"]   # log1p, then scale
SCALE = ["levenshtein_distance", "entropy"]                                         # scale only

W4_GRID = np.arange(0.5, 3.01, 0.25)
W8_GRID = np.arange(1.0, 12.01, 0.5)


def macro_f1_fast(y, p, classes):
    f1 = []
    for c in classes:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def tune_weights(proba, y, classes):
    """Grid search for (w_4, w_8) maximising macro-F1. Class order: classes (sorted, 1/4/8)."""
    best = (-1.0, 1.0, 1.0)
    for w4 in W4_GRID:
        for w8 in W8_GRID:
            p = classes[np.argmax(proba * np.array([1.0, w4, w8]), axis=1)]
            s = macro_f1_fast(y, p, classes)
            if s > best[0]:
                best = (s, w4, w8)
    return np.array([1.0, best[1], best[2]])


class ThresholdedLR(BaseEstimator, ClassifierMixin):
    """Unweighted logistic regression whose decision rule is tuned on inner CV of its training data."""

    def __init__(self, C=1.0, max_iter=3000, inner_folds=3):
        self.C = C
        self.max_iter = max_iter
        self.inner_folds = inner_folds

    def fit(self, X, y):
        y = np.asarray(y)
        base = LogisticRegression(C=self.C, max_iter=self.max_iter)
        cv = StratifiedKFold(self.inner_folds, shuffle=True, random_state=SEED)
        oof = cross_val_predict(base, X, y, cv=cv, method="predict_proba")
        self.lr_ = clone(base).fit(X, y)
        self.classes_ = self.lr_.classes_
        self.decision_weights_ = tune_weights(oof, y, self.classes_)
        self.coef_, self.intercept_ = self.lr_.coef_, self.lr_.intercept_
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.lr_.predict_proba(X) * self.decision_weights_, axis=1)]


def make_pipe(features, extra_binary=(), extra_scale=()):
    """log1p + standardise skewed counts, standardise the rest, pass binary features through."""
    b = [f for f in features if f in BINARY or f in extra_binary]
    l = [f for f in features if f in LOG_SCALE]
    s = [f for f in features if f in SCALE or f in extra_scale]
    steps = []
    if l:
        steps.append(("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                       ("sc", StandardScaler())]), l))
    if s:
        steps.append(("sc", StandardScaler(), s))
    if b:
        steps.append(("bin", "passthrough", b))
    return Pipeline([("pre", ColumnTransformer(steps, verbose_feature_names_out=False)),
                     ("clf", ThresholdedLR())])


# ---------------------------------------------------------------- final feature set (rf_ablation.py)
# The seven features kept by the Random Forest ablation, plus the popularity of the matched domain
# (1/rank of the matched domain in the top-1M list, 0 when there is no match), which the ablation
# showed to improve the forest. Column order matters for the forest (random feature subsets).
FINAL_FEATURES = ["has_match", "subdomain", "tld_different", "num_digits", "registration_age_days", "url_length",
                  "levenshtein_distance", "inv_rank"]


def add_rank_features(df):
    """Add inv_rank = 1/rank and inv_log_rank = 1/log1p(rank) (0 where there is no match) to df."""
    rank = df["matched_domain_rank"]
    df["inv_rank"] = np.where(rank > 0, 1.0 / rank.where(rank > 0, 1), 0.0)
    df["inv_log_rank"] = np.where(rank > 0, 1.0 / np.log1p(rank.where(rank > 0, 1)), 0.0)
    return df
