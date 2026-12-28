"""
Phishing / typosquatting risk checker built on the final model of the thesis (Random Forest, rf_model.py).

The app takes a URL, computes the same raw features that were used to build
matches_with_digits.csv, and passes them to the model saved by rf_model.py (results/rf_model.joblib).
The Random Forest works on the raw feature values. If that file is missing, the logistic regression
saved by logreg.py (results/logreg_model.joblib, a pipeline with its own log1p + scaling) is used instead;
both files have the same format, so the code path is the same.
The model predicts the criticality level (kritiklik_seviyesi): 1 = low, 4 = medium, 8 = high.

Endpoints
    GET  /         demo page (type a URL, see features, level and probabilities)
    POST /check    JSON {"url": "..."} -> prediction (used by the browser extension)
    GET  /health   model and reference-list status

Usage
    python app.py                      # start the server on http://127.0.0.1:5000
    python app.py --url example.com    # one-off check in the terminal, no server
    python app.py --no-whois ...       # skip live WHOIS (registration_age_days = 0)

Install
    pip install flask flask-cors joblib pandas scikit-learn tldextract python-Levenshtein python-whois
"""
import argparse
import csv
import ipaddress
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime, timezone
import json
import urllib.request
from urllib.parse import urlsplit

import joblib
import Levenshtein
import numpy as np
import pandas as pd
import tldextract
from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------------------------------------------------------------- config
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = [os.path.join(HERE, "results", "rf_model.joblib"),        # final model (Random Forest)
               os.path.join(HERE, "rf_model.joblib"),
               os.path.join(HERE, "results", "logreg_model.joblib"),    # fallback: logistic regression
               os.path.join(HERE, "logreg_model.joblib")]
TOP_LIST = os.path.join(HERE, "top-1m.csv")

MAX_LEVENSHTEIN = 2       # a label counts as a match up to this edit distance (dataset max is 2)
WHOIS_TIMEOUT = 8         # seconds
USE_WHOIS = True          # can be turned off with --no-whois

# All features that exist in matches_with_digits.csv. The model uses the subset it was fitted on.
ALL_FEATURES = ["has_match", "subdomain", "tld_different", "num_hyphens", "num_digits",
                "registration_age_days", "url_length", "levenshtein_distance", "entropy", "inv_rank"]

LEVEL_NAMES = {1: "low", 4: "medium", 8: "high"}
# What the browser extension does for each predicted level
LEVEL_ACTIONS = {1: "safe", 4: "suspicious", 8: "danger"}

# Offline public suffix list snapshot, so results do not depend on network access.
EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

app = Flask(__name__)
app.json.sort_keys = False      # keep contributions ordered by size
CORS(app)

# ---------------------------------------------------------------- reference list (top-1m.csv)
RANK = {}                      # full domain -> rank, e.g. "google.com" -> 1
DOMAINS_BY_NAME = defaultdict(list)   # name without suffix -> [(rank, domain, suffix), ...] best rank first
NAMES_BY_LEN = defaultdict(list)


def load_top_list(path=TOP_LIST):
    t0 = time.perf_counter()
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                rank = int(row[0])
            except ValueError:
                continue                       # header
            domain = row[1].strip().lower()
            RANK.setdefault(domain, rank)
            parts = EXTRACT(domain)
            if parts.domain:
                DOMAINS_BY_NAME[parts.domain].append((rank, domain, parts.suffix))
    for name, doms in DOMAINS_BY_NAME.items():
        doms.sort()
        NAMES_BY_LEN[len(name)].append(name)
    print(f"Loaded {len(RANK):,} reference domains ({len(DOMAINS_BY_NAME):,} names) "
          f"in {time.perf_counter() - t0:.1f}s")


# ---------------------------------------------------------------- model
MODEL = None
MODEL_FEATURES = None
DECISION_WEIGHTS = None     # tuned per-class weights saved with the model: level = argmax(P * w)
CLASS8_THRESHOLD = None     # alternative rule: level 8 if P(8) >= threshold
MODEL_FILE = None
AGE_FALLBACK = None         # saved by rf_model.py: training-median ages used when a lookup fails


def load_model():
    global MODEL, MODEL_FEATURES, MODEL_FILE, CLASS8_THRESHOLD, DECISION_WEIGHTS, AGE_FALLBACK
    for path in MODEL_PATHS:
        if os.path.exists(path):
            obj = joblib.load(path)
            if isinstance(obj, dict):                  # {"model": pipe, "features": [...], "decision_weights": [...]}
                MODEL = obj["model"]
                DECISION_WEIGHTS = obj.get("decision_weights")
                AGE_FALLBACK = obj.get("age_fallback")
                if obj.get("classes") is not None and [int(c) for c in obj["classes"]] != [int(c) for c in MODEL.classes_]:
                    sys.exit(f"{path}: saved 'classes' do not match the model's classes_.")
                MODEL_FEATURES = list(obj.get("features") or getattr(MODEL, "feature_names_in_", []))
                CLASS8_THRESHOLD = next((obj[k] for k in ("class8_threshold", "threshold_class8", "threshold")
                                         if obj.get(k) is not None), None)
            else:                                      # plain pipeline fitted on a DataFrame
                MODEL = obj
                MODEL_FEATURES = list(getattr(obj, "feature_names_in_", []))
                CLASS8_THRESHOLD = getattr(obj, "class8_threshold_", None)
            if DECISION_WEIGHTS is not None:
                DECISION_WEIGHTS = [float(w) for w in DECISION_WEIGHTS]
                if len(DECISION_WEIGHTS) != len(MODEL.classes_):
                    sys.exit(f"{path}: decision_weights must have one weight per class {list(MODEL.classes_)}.")
            if CLASS8_THRESHOLD is not None:
                CLASS8_THRESHOLD = float(CLASS8_THRESHOLD)
                if 8 not in [int(c) for c in MODEL.classes_]:
                    sys.exit(f"{path}: a class-8 threshold is saved but the model has no class 8.")
            if not MODEL_FEATURES:
                sys.exit(f"{path}: cannot tell which features the model uses. "
                         "Fit it on a DataFrame or save {'model': ..., 'features': [...]}.")
            unknown = set(MODEL_FEATURES) - set(ALL_FEATURES)
            if unknown:
                sys.exit(f"{path}: model expects features the app cannot compute: {sorted(unknown)}")
            MODEL_FILE = path
            print(f"Loaded model {path}\n  features: {MODEL_FEATURES}\n  classes : {[int(c) for c in MODEL.classes_]}"
                  f"\n  decision rule: {decision_rule()}")
            return
    sys.exit("No saved model found. Run `python rf_model.py matches_with_digits.csv` (or logreg.py) first "
             f"(looked in: {', '.join(MODEL_PATHS)}).")


# ---------------------------------------------------------------- feature extraction
def normalize_host(url):
    """'https://www.Example.com:443/login?x=1' -> 'example.com'"""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    host = (urlsplit(url).hostname or "").strip(".").lower()
    if host.startswith("www."):        # the reference list and the dataset use bare domains
        host = host[4:]
    return host


def shannon_entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(s.count(c) / n * math.log2(s.count(c) / n) for c in set(s))


def closest_name(label, suffix):
    """
    Closest reference domain for one label, within MAX_LEVENSHTEIN.
    Sort key: (edit distance, exact name but different TLD, rank): for an exact name the
    domain with the same TLD as the checked URL is preferred, otherwise the more popular one.
    Returns (key, domain) or None.
    """
    best = None
    for length in range(len(label) - MAX_LEVENSHTEIN, len(label) + MAX_LEVENSHTEIN + 1):
        for name in NAMES_BY_LEN.get(length, ()):
            d = Levenshtein.distance(label, name, score_cutoff=MAX_LEVENSHTEIN)
            if d > MAX_LEVENSHTEIN:
                continue
            doms = DOMAINS_BY_NAME[name]
            rank, domain, suf = next((x for x in doms if x[2] == suffix), doms[0]) if d == 0 else doms[0]
            key = (d, int(d == 0 and suf != suffix), rank)
            if best is None or key < best[0]:
                best = (key, domain)
    return best


def find_match(host, parts):
    """
    Brand match against top-1m.csv, following how the dataset was built:
      * the exact host in the list matches itself;
      * a host with a subdomain is compared by its subdomain labels
        (e.g. 'sahibinden.get-guvenliodeme.online' -> sahibinden.com), because the
        registered part of such hosts is usually a hosting service (duckdns.org, herokuapp.com);
      * otherwise the registered name is compared (e.g. 'trendyoll.my' -> trendyol.com).
    Among candidates the smallest edit distance wins, then (for exact names) the same TLD, then the best rank.
    """
    if host in RANK:
        return {"domain": host, "rank": RANK[host], "distance": 0}
    labels = [l for l in parts.subdomain.split(".") if l] if parts.subdomain else [parts.domain]
    best = None
    for label in labels:
        cand = closest_name(label, parts.suffix)
        if cand and (best is None or cand[0] < best[0]):
            best = cand
    if best is None:
        return None
    (distance, _, rank), domain = best
    return {"domain": domain, "rank": rank, "distance": distance}


def _naive_datetime(value):
    """datetime or date string -> naive UTC datetime (None if it cannot be read)."""
    if isinstance(value, str):
        from dateutil import parser
        try:
            value = parser.parse(value)
        except (ValueError, OverflowError):
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _whois_creation(domain):
    """Creation date from WHOIS (python-whois). Some registries (e.g. .com) return a list that mixes
    timezone-aware and naive dates, so every entry is normalised before taking the earliest."""
    import whois                       # python-whois
    created = whois.whois(domain).creation_date
    values = created if isinstance(created, (list, tuple)) else [created]
    dates = [d for d in (_naive_datetime(v) for v in values) if d]
    return min(dates) if dates else None


def _rdap_creation(domain):
    """Fallback: creation date from RDAP (the HTTPS/JSON successor of WHOIS) via rdap.org."""
    req = urllib.request.Request(f"https://rdap.org/domain/{domain}",
                                 headers={"Accept": "application/rdap+json"})
    with urllib.request.urlopen(req, timeout=WHOIS_TIMEOUT) as resp:
        data = json.load(resp)
    for event in data.get("events", []):
        if event.get("eventAction") == "registration":
            return _naive_datetime(event.get("eventDate"))
    return None


AGE_CACHE = {}                         # registered domain -> (age_days, source); only successful lookups


def registration_age_days(registered_domain):
    """Days since registration, from WHOIS, then RDAP if WHOIS fails; 0 when unknown (as in the dataset)."""
    if not USE_WHOIS or not registered_domain:
        return 0, "skipped"
    if registered_domain in AGE_CACHE:
        return AGE_CACHE[registered_domain]
    errors = []
    for source, lookup in (("whois", _whois_creation), ("rdap", _rdap_creation)):
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                created = pool.submit(lookup, registered_domain).result(timeout=WHOIS_TIMEOUT + 2)
        except FutureTimeout:
            errors.append(f"{source}: timeout")
            continue
        except Exception as e:
            errors.append(f"{source}: {type(e).__name__}: {e}"[:160])
            continue
        if created:
            result = (max((datetime.now(timezone.utc).replace(tzinfo=None) - created).days, 0), f"ok ({source}, created {created.date()})")
            AGE_CACHE[registered_domain] = result
            return result
        errors.append(f"{source}: no creation date")
    return 0, "failed -> age 0 | " + " | ".join(errors)


def extract_features(url):
    host = normalize_host(url)
    if not host:
        raise ValueError("Could not read a host name from the URL.")
    parts = EXTRACT(host)
    if not parts.suffix:
        if host.replace(".", "").isdigit():
            return ip_features(host)
        raise ValueError(f"'{host}' has no public suffix (TLD), so it is not an external domain.")

    without_suffix = host[: -(len(parts.suffix) + 1)]           # 'paypal-login.secure' for paypal-login.secure.com
    has_sub = int(bool(parts.subdomain))
    match = find_match(host, parts)

    # The dataset has registration_age_days = 0 for every host with a subdomain
    # (WHOIS was queried for the full host name). Keep that to match the training data.
    if has_sub:
        age, whois_status = 0, "not queried (subdomain, as in the dataset)"
    else:
        age, whois_status = registration_age_days(f"{parts.domain}.{parts.suffix}")

    features = {
        "has_match": int(match is not None),
        "subdomain": has_sub,
        "tld_different": int(match is not None and EXTRACT(match["domain"]).suffix != parts.suffix),
        "num_hyphens": host.count("-"),
        "num_digits": sum(c.isdigit() for c in host),
        "registration_age_days": age,
        "url_length": len(without_suffix),
        "levenshtein_distance": match["distance"] if match else 0,
        "entropy": round(shannon_entropy(without_suffix), 4),
        # popularity of the matched domain: 1 / its rank in the top-1M list, 0 without a match
        "inv_rank": 1.0 / match["rank"] if match and match["rank"] > 0 else 0.0,
    }
    features, whois_status = apply_age_fallback(features, whois_status)
    return host, features, match, whois_status


def apply_age_fallback(features, whois_status, is_ip=False):
    """
    In the dataset only hosts with a subdomain have registration_age_days = 0; every other host
    (bare IP addresses included) has a real age. A failed or skipped lookup would therefore give the
    model an input it never saw, which the Random Forest can map to an arbitrary level (an exact
    top-1M domain with age 0 does not occur in the data). When the saved model provides training
    medians, the age is replaced by the median of the matching group and the status says so.
    """
    if not AGE_FALLBACK or features["subdomain"] or (not is_ip and whois_status.startswith("ok")):
        return features, whois_status
    if is_ip:
        group = "ip"
    elif not features["has_match"]:
        group = "no_match"
    elif features["levenshtein_distance"] == 0 and not features["tld_different"]:
        group = "exact_match"                     # the host is itself on the top-1M list
    else:
        group = "lookalike"                       # near miss or another TLD of a listed name
    features["registration_age_days"] = int(round(AGE_FALLBACK[group]))
    return features, f"{whois_status} -> age unknown, training median used ({group}: " \
                      f"{features['registration_age_days']} days)"


def ip_features(host):
    """
    Bare IP addresses (about 1% of the dataset, mostly level 8): no brand match, no subdomain,
    length and entropy over the whole string. Domain WHOIS does not apply to an IP, so the age is 0.
    """
    features = {
        "has_match": 0, "subdomain": 0, "tld_different": 0,
        "num_hyphens": host.count("-"),
        "num_digits": sum(c.isdigit() for c in host),
        "registration_age_days": 0,
        "url_length": len(host),
        "levenshtein_distance": 0,
        "entropy": round(shannon_entropy(host), 4),
        "inv_rank": 0.0,
    }
    features, status = apply_age_fallback(features, "not queried (IP address)", is_ip=True)
    return host, features, None, status


# ---------------------------------------------------------------- prediction
def feature_contributions(X, predicted):
    """Coefficient x transformed value for the predicted class (log-odds contribution per feature)."""
    try:
        pre, clf = MODEL[:-1], MODEL[-1]
        z = np.asarray(pre.transform(X))[0]
        try:
            names = [n.split("__")[-1] for n in pre.get_feature_names_out()]
        except Exception:
            names = MODEL_FEATURES
        row = list(clf.classes_).index(predicted) if len(clf.classes_) > 2 else 0
        sign = 1 if len(clf.classes_) > 2 or predicted == clf.classes_[1] else -1
        contrib = {n: round(float(sign * c * v), 4) for n, c, v in zip(names, clf.coef_[row], z)}
        return dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))
    except Exception:
        return {}


def decision_rule():
    if DECISION_WEIGHTS is not None:
        w = ", ".join(f"w{int(c)}={x:g}" for c, x in zip(MODEL.classes_, DECISION_WEIGHTS))
        return f"argmax(P x weights), {w}"
    if CLASS8_THRESHOLD is not None:
        return f"level 8 if P(8) >= {CLASS8_THRESHOLD:g}, else argmax"
    return "argmax(P)"


def predict_level(proba, classes):
    """
    Same decision rule as rf_model.py / logreg.py. With decision_weights: the level with the largest
    P(level) x weight (weights tuned for macro-F1 on the training data). With a class-8
    threshold: level 8 if P(8) >= threshold, else the more likely other level. Otherwise argmax.
    """
    if DECISION_WEIGHTS is not None:
        return classes[int(np.argmax(np.asarray(proba) * np.asarray(DECISION_WEIGHTS)))]
    if CLASS8_THRESHOLD is None:
        return classes[int(np.argmax(proba))]
    i8 = classes.index(8)
    if proba[i8] >= CLASS8_THRESHOLD:
        return 8
    rest = [i for i in range(len(classes)) if i != i8]
    return classes[max(rest, key=lambda i: proba[i])]


def is_local_host(host):
    """localhost, loopback and private-network addresses are never checked (e.g. this app's own page)."""
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


def decision_probabilities(proba):
    """
    Probabilities after the decision rule's class weights, renormalised to sum to 1.
    Their argmax is exactly the predicted level, so a score built on them agrees with the level.
    """
    p = np.asarray(proba, dtype=float)
    if DECISION_WEIGHTS is not None:
        p = p * np.asarray(DECISION_WEIGHTS)
    return p / p.sum()


def check_url(url):
    host = normalize_host(url)
    if host and is_local_host(host):
        return {"url": url, "host": host, "predicted_level": None, "level_name": "local",
                "action": "not_checked", "block": False, "score": 0.0, "match": None,
                "note": "Local or private address, not checked."}

    host, features, match, whois_status = extract_features(url)
    X = pd.DataFrame([[features[f] for f in MODEL_FEATURES]], columns=MODEL_FEATURES)
    proba = MODEL.predict_proba(X)[0]
    classes = [int(c) for c in MODEL.classes_]
    predicted = predict_level(proba, classes)

    # 0-100 risk score = expected criticality level under the decision probabilities,
    # rescaled from [lowest, highest] level. Same weights as the decision rule, so a
    # level-8 prediction always scores higher than the same URL would as level 1.
    dproba = decision_probabilities(proba)
    expected = float(np.dot(dproba, classes))
    lo, hi = min(classes), max(classes)
    score = round(100 * (expected - lo) / (hi - lo), 2) if hi > lo else 0.0
    action = LEVEL_ACTIONS.get(predicted, "not_checked")
    print(f"[check] {host} -> level {predicted} ({action}), score {score} | "
          f"model input {dict((f, features[f]) for f in MODEL_FEATURES)} | "
          f"match {match['domain'] if match else None} | age source: {whois_status}", flush=True)

    return {
        "url": url,
        "host": host,
        "predicted_level": predicted,
        "level_name": LEVEL_NAMES.get(predicted, str(predicted)),
        "action": action,                        # safe / suspicious / danger, used by the extension popup
        "block": action == "danger",
        "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, proba)},
        "decision_probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, dproba)},
        "score": score,
        "match": match["domain"] if match else None,
        "match_rank": match["rank"] if match else None,
        "features": features,
        "used_features": MODEL_FEATURES,
        "decision_rule": decision_rule(),
        "contributions": feature_contributions(X, predicted),
        "whois": whois_status,
    }


# ---------------------------------------------------------------- web
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>URL risk checker</title>
<style>
 :root{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1b;--mute:#6b6b66;--line:#e3e3de;--low:#2e7d32;--med:#b26a00;--high:#c62828}
 body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
 main{max-width:760px;margin:40px auto;padding:0 16px}
 h1{font-size:22px;margin:0 0 4px} p.sub{color:var(--mute);margin:0 0 20px}
 form{display:flex;gap:8px} input{flex:1;min-width:0;padding:10px 12px;border:1px solid var(--line);border-radius:8px;font-size:15px}
 button{padding:10px 18px;border:0;border-radius:8px;background:var(--fg);color:#fff;font-size:15px;cursor:pointer}
 .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-top:18px}
 .level{font-size:28px;font-weight:700} .low{color:var(--low)} .medium{color:var(--med)} .high{color:var(--high)}
 .bar{height:10px;border-radius:5px;background:var(--line);overflow:hidden;margin:4px 0 10px}
 .bar>div{height:100%} table{width:100%;border-collapse:collapse;font-size:14px}
 td{padding:5px 0;border-bottom:1px solid var(--line)} td:last-child{text-align:right;font-variant-numeric:tabular-nums}
 h3{font-size:14px;margin:16px 0 6px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
 .err{color:var(--high)} .mute{color:var(--mute)}
</style></head><body><main>
<h1>URL risk checker</h1>
<p class="sub">Logistic regression on matches_with_digits.csv. Levels: 1 low, 4 medium, 8 high.</p>
<form id="f"><input id="u" placeholder="e.g. sahibinden.guvenli-odeme.online" autofocus><button>Check</button></form>
<div id="out"></div>
</main><script>
const colors={"1":"var(--low)","4":"var(--med)","8":"var(--high)"};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
document.getElementById("f").onsubmit=async e=>{
 e.preventDefault(); const out=document.getElementById("out");
 out.innerHTML='<div class="card mute">Checking (WHOIS can take a few seconds)…</div>';
 try{
  const r=await fetch("/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({url:document.getElementById("u").value})});
  const d=await r.json(); if(!r.ok) throw new Error(d.error||r.statusText);
  if(d.predicted_level==null){out.innerHTML=`<div class="card mute">${esc(d.host)}: ${esc(d.note||"not checked")}</div>`;return;}
  const probs=Object.entries(d.probabilities).map(([c,p])=>`<div>Level ${c}: ${(p*100).toFixed(1)}%</div><div class="bar"><div style="width:${p*100}%;background:${colors[c]||"#888"}"></div></div>`).join("");
  const feats=Object.entries(d.features).map(([k,v])=>`<tr><td>${esc(k)}${d.used_features.includes(k)?"":' <span class="mute">(not used by model)</span>'}</td><td>${esc(v)}</td></tr>`).join("");
  const contrib=Object.entries(d.contributions).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${v>0?"+":""}${v.toFixed(3)}</td></tr>`).join("");
  out.innerHTML=`<div class="card"><div class="mute">${esc(d.host)}</div>
   <div class="level ${d.level_name}">Level ${d.predicted_level} (${d.level_name}) · extension: ${esc(d.action)}</div>
   <div class="mute">Risk score ${d.score} / 100 · closest brand: ${d.match?esc(d.match)+" (rank "+d.match_rank+")":"none"} · WHOIS: ${esc(d.whois)}${d.decision_rule!=="argmax(P)"?" · decision: "+esc(d.decision_rule):""}</div>
   <h3>Model probabilities</h3>${probs}<h3>Features</h3><table>${feats}</table>
   ${contrib?`<h3>Contribution to level ${d.predicted_level} (log-odds)</h3><table>${contrib}</table>`:""}</div>`;
 }catch(err){out.innerHTML=`<div class="card err">${esc(err.message)}</div>`}
};
</script></body></html>"""


@app.get("/")
def index():
    return PAGE


@app.get("/health")
def health():
    return jsonify({"model": MODEL_FILE, "features": MODEL_FEATURES, "decision_rule": decision_rule(),
                    "classes": [int(c) for c in MODEL.classes_], "reference_domains": len(RANK)})


@app.post("/check")
def check():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Send JSON like {\"url\": \"example.com\"}."}), 400
    try:
        return jsonify(check_url(url))
    except ValueError as e:
        return jsonify({"error": str(e), "score": 0.0, "match": None}), 422


def main():
    global USE_WHOIS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", action="append", help="check this URL and exit (can be repeated)")
    ap.add_argument("--no-whois", action="store_true", help="skip WHOIS (registration_age_days = 0)")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    USE_WHOIS = not args.no_whois

    load_model()
    load_top_list()
    if args.url:
        for u in args.url:
            try:
                r = check_url(u)
            except ValueError as e:
                print(f"\n{u}: {e}")
                continue
            print(f"\n{r['host']}  ->  level {r['predicted_level']} ({r['level_name']}), score {r['score']}")
            print(f"  probabilities : {r['probabilities']}")
            print(f"  closest brand : {r['match']} (rank {r['match_rank']})   WHOIS: {r['whois']}")
            print(f"  features      : {r['features']}")
        return
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
