# Typosquatting criticality checker

Predicts how risky a domain name is on three criticality levels: 1 (low), 4 (medium) and 8 (high).
It compares the domain with the one million most popular domains, looks up its registration age,
and passes eight features to a Random Forest. A Chrome extension shows the result for each page you visit.

This is the code of a thesis project.

## Run the app

Tested with Python 3.13.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and type a domain. The trained model is included, so no training is needed.

Check a domain in the terminal instead:

```
python app.py --url google.com
python app.py --no-whois --url google.com     # without the live registration lookup
```

The registration age comes from WHOIS, then RDAP (rdap.org), so the checked domain is sent to those services.
If the lookup fails or is skipped, the app uses a typical age from the training data and says so.

### Chrome extension

1. Start `app.py`.
2. Open `chrome://extensions` and turn on Developer mode.
3. Click "Load unpacked" and choose the `extension` folder.

Level 1 shows a green popup, level 4 a yellow popup, and level 8 a full-page red warning.
The extension sends the address of every page you open to the app on your own computer.

## Results

Random Forest on the hold-out part (15,184 domains, never used for training or tuning):

| Level | Precision | Recall | F1 |
|---|---|---|---|
| 1 | 0.991 | 0.967 | 0.979 |
| 4 | 0.918 | 0.964 | 0.941 |
| 8 | 0.546 | 0.432 | 0.482 |

Accuracy is 0.941 and macro-F1 is 0.801. The model misses more than half of the level 8 domains, mostly by
rating them level 4, so a result below 8 does not mean that a site is safe.

## Data

- `matches_with_digits.csv`, the labelled dataset (75,959 domains), was obtained from the Turkish Cybersecurity
  Directorate (Siber Güvenlik Başkanlığı) and is **not included**. The app runs without it. The training and
  experiment scripts need it in this folder.
- `top-1m.csv` is the list of the one million most popular domains, from [Tranco](https://tranco-list.eu).
- Output files that list dataset domains with their labels are also left out of `results/`.

## Scripts

With the dataset in place, run the scripts from this folder. They write to `results/`.

| Script | Purpose |
|---|---|
| `rf_grid.py` | Random Forest parameter grid |
| `baseline_models.py` | Comparison of the classifiers |
| `rf_ablation.py` | Random Forest ablation and feature selection |
| `rf_model.py` | Trains and evaluates the final model, saves `results/rf_model.joblib` |
| `rf_imbalance.py`, `sampling_experiments.py` | Decision rule compared with resampling |
| `ablation_logreg.py`, `logreg.py`, `compare_models.py` | Logistic regression: ablation, coefficients, set-ups |
| `jury_experiments.py` | Alternative models and sampling experiments |
| `misclassified.py`, `example_pairs.py`, `error_overlap_figure.py` | Error analysis |
| `label_review.py` | Label consistency checks and review sheet |
| `tree_figure.py` | Decision tree figure |
| `model_utils.py` | Shared features, pipeline and decision rule |

`ablation_logreg.py` needs the dataset path: `python ablation_logreg.py matches_with_digits.csv`.
Run `example_pairs.py` before `error_overlap_figure.py`.
For the errors of the final model, run `python misclassified.py --model results/rf_model.joblib --tag rf`.
