"""
Label validity check requested by the jury (question 2): are the labels of the
suspicious (class 4) and malicious (class 8) domains consistent?

Two parts:

1. Automatic consistency checks on the cleaned data (no human needed)
   a. Duplicate host names in the raw data that carry different labels.
   b. Hosts that share a registered domain (e.g. many hosts under one dynamic-DNS or
      hosting service): how often do they carry different labels (4 and 8)?
   c. Out-of-fold label check: the final model set-up (model_utils.make_pipe, 7 features) is
      trained with 5-fold CV on the whole cleaned data; rows whose own label gets a very low
      out-of-fold probability (< 0.05) while another class gets > 0.80 are flagged as
      "possible label issues" (simplified confident-learning check).

2. A blind review sheet for a human rater (Tahir Hoca or another expert)
   15 hold-out hosts, chosen with a fixed seed from four groups:
     A  6 x true 8, predicted 4 with high confidence   (the main error of the model)
     B  4 x true 4, predicted 8 with high confidence
     C  3 x true 8, predicted 8 (control)
     D  2 x true 4, predicted 4 (control)
   The rater sees only the host name, in random order, and writes a level (1 / 4 / 8).
   The dataset label and the model prediction are kept in a separate key file.

Usage:
    python label_review.py [matches_with_digits.csv] [output_dir]          # checks + sheet
    python label_review.py --score results/label_review_sheet.xlsx         # after the rater filled it in

Outputs (output_dir, default "results"):
    label_consistency.txt        results of the automatic checks
    label_domain_groups.csv      registered domains that hold hosts of both class 4 and class 8
    label_issue_candidates.csv   rows flagged by the out-of-fold check
    label_review_sheet.xlsx      the sheet for the rater (no labels in it)
    label_review_key.csv         dataset label, model prediction and probabilities for each sheet row
    label_review_agreement.txt   (with --score) agreement and Cohen's kappa

Install:
    pip install pandas numpy scikit-learn openpyxl tldextract
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_utils import SEED, make_pipe   # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

CLASSES = [1, 4, 8]
LABEL_MERGE = {2: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 8, 10: 8}
FEATURES = ["has_match", "subdomain", "tld_different", "num_digits",
            "registration_age_days", "url_length", "levenshtein_distance"]
GROUPS = {"A": (8, 4, 6), "B": (4, 8, 4), "C": (8, 8, 3), "D": (4, 4, 2)}   # true, predicted, how many
LEVELS_TR = {1: "1 - Düşük kritiklik", 4: "4 - Orta kritiklik (şüpheli)", 8: "8 - Yüksek kritiklik (zararlı)"}


_EXTRACT = None


def registered_domain(host):
    """Registered domain (eTLD+1) of a host, with the public-suffix list bundled in tldextract."""
    global _EXTRACT
    if _EXTRACT is None:
        import tldextract
        _EXTRACT = tldextract.TLDExtract(suffix_list_urls=())   # no network access needed
    r = _EXTRACT(host)
    return (r.domain + "." + r.suffix) if r.domain and r.suffix else host


def is_ip(h):
    """Bare IP addresses (in the data they appear with or without dots); left out of the sheet,
    because a rater cannot judge them from the name."""
    return h.replace(".", "").isdigit()


def checks_and_sheet(csv, out):
    os.makedirs(out, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    raw = pd.read_csv(csv, encoding="utf-8-sig")
    # ---------------------------------------------------------------- a. duplicate hosts with different labels
    g = raw.groupby("url")["label"].agg(["nunique", "count", lambda s: sorted(set(s))])
    g.columns = ["n_labels", "n_rows", "labels"]
    conflict = g[g.n_labels > 1]
    say("a. Duplicate host names in the raw data")
    say(f"   repeated hosts: {int((g.n_rows > 1).sum())}, of which with different labels: {len(conflict)}")
    say("   label pairs: " + ", ".join(f"{u} {l}" for u, l in conflict["labels"].items()))
    say()

    # ---------------------------------------------------------------- cleaning (same as logreg.py)
    df = raw.drop_duplicates(subset="url").copy()
    df["raw_label"] = df["label"]
    df["label"] = df["label"].replace(LABEL_MERGE)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    df["reg_domain"] = df["url"].map(registered_domain)

    # ---------------------------------------------------------------- b. hosts under the same registered domain
    sub = df[df.subdomain == 1]
    grp = sub.groupby("reg_domain")["label"].agg(n="count", n1=lambda s: (s == 1).sum(),
                                                 n4=lambda s: (s == 4).sum(), n8=lambda s: (s == 8).sum())
    multi = grp[grp.n >= 2]
    mixed48 = multi[(multi.n4 > 0) & (multi.n8 > 0)].sort_values("n", ascending=False)
    rows48 = sub[sub.reg_domain.isin(mixed48.index) & sub.label.isin([4, 8])]
    say("b. Hosts with a subdomain, grouped by registered domain")
    say(f"   hosts with a subdomain: {len(sub):,}; registered domains with >= 2 such hosts: {len(multi):,}")
    say(f"   registered domains that hold hosts of BOTH class 4 and class 8: {len(mixed48)}")
    say(f"   class 8 hosts with a subdomain: {int((sub.label == 8).sum()):,}, of which under such a mixed "
        f"domain: {int((rows48.label == 8).sum()):,}")
    say("   largest mixed domains (hosts: class 1 / 4 / 8):")
    for d, r in mixed48.head(12).iterrows():
        say(f"     {d:35s} {r.n:5d}: {r.n1} / {r.n4} / {r.n8}")
    mixed48.to_csv(os.path.join(out, "label_domain_groups.csv"))
    say()

    # ---------------------------------------------------------------- c. out-of-fold label check (whole cleaned data)
    X, y = df[FEATURES], df["label"].values
    oof = cross_val_predict(make_pipe(FEATURES), X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")
    cls = np.array(CLASSES)
    own = oof[np.arange(len(y)), np.searchsorted(cls, y)]
    other_max = np.where(np.eye(3, dtype=bool)[np.searchsorted(cls, y)], -1, oof).max(1)
    other_cls = cls[np.where(np.eye(3, dtype=bool)[np.searchsorted(cls, y)], -1, oof).argmax(1)]
    flag = (own < 0.05) & (other_max > 0.80)
    cand = df.loc[flag, ["url", "label", "raw_label"] + FEATURES].copy()
    cand["oof_p_own_label"] = own[flag].round(3)
    cand["oof_likely_class"] = other_cls[flag]
    cand["oof_p_likely"] = other_max[flag].round(3)
    cand.sort_values("oof_p_own_label").to_csv(os.path.join(out, "label_issue_candidates.csv"), index=False)
    say("c. Out-of-fold label check (5-fold CV on the cleaned data, final model set-up)")
    say("   flagged: P(own label) < 0.05 and P(another class) > 0.80")
    for c in CLASSES:
        m = y == c
        say(f"   class {c}: {int(flag[m].sum()):5d} of {int(m.sum()):6,} rows flagged ({flag[m].mean():.1%})"
            f"   -> most likely: {pd.Series(other_cls[flag & m]).value_counts().to_dict()}")
    say()

    # ---------------------------------------------------------------- review sheet from the hold-out part
    train, hold = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    model = clone(make_pipe(FEATURES)).fit(train[FEATURES], train["label"].values)
    P = model.predict_proba(hold[FEATURES])
    hold = hold.copy()
    hold["pred"] = model.predict(hold[FEATURES])
    hold[["P1", "P4", "P8"]] = P
    rng = np.random.RandomState(SEED)
    picks = []
    for gname, (t, p, n) in GROUPS.items():
        cand_g = hold[(hold.label == t) & (hold.pred == p) & ~hold.url.map(is_ip)]
        cand_g = cand_g.sort_values(f"P{p}", ascending=False).drop_duplicates("reg_domain").head(30)
        take = cand_g.iloc[rng.choice(len(cand_g), size=n, replace=False)].copy()
        take["group"] = gname
        picks.append(take)
    sel = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sel["item"] = np.arange(1, len(sel) + 1)

    key = sel[["item", "url", "group", "label", "raw_label", "pred", "P1", "P4", "P8"] + FEATURES].copy()
    key[["P1", "P4", "P8"]] = key[["P1", "P4", "P8"]].round(3)
    key = key.rename(columns={"label": "dataset_label", "pred": "model_pred"})
    key.to_csv(os.path.join(out, "label_review_key.csv"), index=False)
    write_sheet(sel, os.path.join(out, "label_review_sheet.xlsx"))
    say(f"Review sheet: {len(sel)} hosts (groups {', '.join(f'{k}={v[2]}' for k, v in GROUPS.items())}) "
        f"-> label_review_sheet.xlsx, key -> label_review_key.csv")
    with open(os.path.join(out, "label_consistency.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def write_sheet(sel, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ins = wb.active
    ins.title = "Açıklama"
    text = [
        "Etiket tutarlılığı değerlendirmesi",
        "",
        "Bu formda 15 alan adı (host) vardır. Her biri için, yalnızca alan adına ve isterseniz açık kaynaklarda",
        "(WHOIS, VirusTotal, arama motoru vb.) yapacağınız incelemeye dayanarak bir kritiklik düzeyi seçiniz.",
        "",
        "Düzeyler:",
        "   1 = Düşük kritiklik (meşru / zararsız görünüyor)",
        "   4 = Orta kritiklik (şüpheli; taklit ya da kötüye kullanım olasılığı var)",
        "   8 = Yüksek kritiklik (zararlı; açık bir oltalama / sahtecilik / zararlı yazılım unsuru)",
        "",
        "Lütfen 'Değerlendirme' sütununa 1, 4 veya 8 yazınız. 'Güven' sütununa 1 (emin değilim),",
        "2 (kısmen eminim) veya 3 (eminim) yazabilirsiniz. Gerekçenizi 'Not' sütununa kısaca ekleyebilirsiniz.",
        "",
        "Veri setindeki etiket ve modelin tahmini bilerek gösterilmemiştir; sıralama rastgeledir.",
        "Alan adlarına tıklamayınız / tarayıcıda açmayınız; bazıları zararlı olabilir.",
    ]
    for i, t in enumerate(text, 1):
        ins.cell(row=i, column=1, value=t)
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 110

    ws = wb.create_sheet("Değerlendirme")
    head = ["No", "Alan adı (host)", "Değerlendirme (1/4/8)", "Güven (1-3)", "Not"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for _, r in sel.iterrows():
        # defanged so that the host is not turned into a link
        ws.append([int(r["item"]), r["url"].replace(".", "[.]"), None, None, None])
    fill = PatternFill("solid", fgColor="FFF2CC")
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=5):
        for c in row:
            c.fill = fill
    dv = DataValidation(type="list", formula1='"1,4,8"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"1,2,3"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"C2:C{len(sel) + 1}")
    dv2.add(f"D2:D{len(sel) + 1}")
    for col, w in zip("ABCDE", [6, 52, 22, 13, 60]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    wb.save(path)


def score(sheet_path):
    """Compare the rater's levels with the dataset labels (needs label_review_key.csv next to the sheet)."""
    from sklearn.metrics import cohen_kappa_score
    out = os.path.dirname(os.path.abspath(sheet_path))
    key = pd.read_csv(os.path.join(out, "label_review_key.csv"))
    s = pd.read_excel(sheet_path, sheet_name="Değerlendirme")
    s.columns = ["item", "host", "rater", "confidence", "note"]
    m = key.merge(s[["item", "rater", "confidence", "note"]], on="item")
    m = m[m["rater"].notna()].copy()
    m["rater"] = m["rater"].astype(int)
    lines = [f"Rated hosts: {len(m)} of {len(key)}"]
    lines.append(f"Agreement with the dataset label: {(m.rater == m.dataset_label).mean():.1%}   "
                 f"Cohen's kappa: {cohen_kappa_score(m.dataset_label, m.rater, labels=CLASSES):.3f}")
    lines.append(f"Agreement with the model prediction: {(m.rater == m.model_pred).mean():.1%}   "
                 f"Cohen's kappa: {cohen_kappa_score(m.model_pred, m.rater, labels=CLASSES):.3f}")
    lines.append("\nBy group (A: true 8 -> pred 4, B: true 4 -> pred 8, C: 8 -> 8, D: 4 -> 4):")
    for gname, gm in m.groupby("group"):
        lines.append(f"  {gname}: n={len(gm)}  rater = dataset label {(gm.rater == gm.dataset_label).sum()}, "
                     f"rater = model {(gm.rater == gm.model_pred).sum()}")
    lines.append("\nRater level (rows) vs dataset label (columns):")
    lines.append(pd.crosstab(m.rater, m.dataset_label).to_string())
    lines.append("\nPer host:")
    lines.append(m[["item", "url", "group", "dataset_label", "model_pred", "rater", "confidence", "note"]]
                 .to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out, "label_review_agreement.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--score":
        score(sys.argv[2])
    else:
        checks_and_sheet(sys.argv[1] if len(sys.argv) > 1 else "matches_with_digits.csv",
                         sys.argv[2] if len(sys.argv) > 2 else "results")
