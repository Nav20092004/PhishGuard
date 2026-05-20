"""
PhishGuard — Phishing Email Detection Web App
=============================================
Usage:
    pip install flask flask-cors scikit-learn pandas numpy
    python app.py

Then open: http://localhost:5000
CSV file (phishing_email.csv) must be in the same directory.
Columns expected: 'text' (email body) and 'label' (0=legitimate, 1=phishing)
"""

import os, re, json, time, threading, webbrowser
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
import scipy.sparse as sp

# ─────────────────────────────────────────────────────────────────────────────
# Global model state
# ─────────────────────────────────────────────────────────────────────────────
MODEL_STATE = {
    "ready": False,
    "error": None,
    "accuracy": 0,
    "precision": 0,
    "recall": 0,
    "f1": 0,
    "train_size": 0,
    "test_size": 0,
    "total_samples": 0,
    "phishing_count": 0,
    "legit_count": 0,
    "confusion": [[0,0],[0,0]],
    "trained_at": None,
    "top_phishing_words": [],
    "top_legit_words": [],
}
ANALYSIS_HISTORY = []
pipeline = None
tfidf_vectorizer = None  # standalone reference for interpretability

# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
URGENCY_WORDS = [
    'urgent', 'immediately', 'asap', 'act now', 'expire', 'expires',
    'last chance', 'limited time', 'deadline', 'today only', 'hurry',
    'do not delay', 'right away', 'without delay', 'time sensitive'
]
THREAT_WORDS = [
    'suspended', 'blocked', 'locked', 'unauthorized', 'suspicious activity',
    'security breach', 'compromised', 'hacked', 'violation', 'illegal',
    'disabled', 'terminated', 'restricted', 'fraud detected'
]
REWARD_WORDS = [
    'winner', 'won', 'prize', 'reward', 'gift card', 'lottery',
    'selected', 'congratulations', 'free', 'bonus', 'jackpot', 'lucky'
]
CREDENTIAL_WORDS = [
    'verify', 'confirm', 'validate', 'authenticate', 'login', 'sign in',
    'password', 'username', 'credential', 'account details', 'ssn',
    'social security', 'credit card', 'bank account', 'pin number'
]
BRAND_IMPERSONATION = [
    'paypal', 'amazon', 'microsoft', 'apple', 'google', 'facebook',
    'netflix', 'bank of america', 'chase', 'wells fargo', 'irs', 'usps',
    'fedex', 'ups', 'dhl', 'citibank', 'hsbc'
]

URL_PATTERN = re.compile(r'http[s]?://\S+|www\.\S+', re.IGNORECASE)
IP_URL_PATTERN = re.compile(r'http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', re.IGNORECASE)
SUSPICIOUS_TLDS = ['.xyz', '.tk', '.ml', '.ga', '.cf', '.gq', '.info', '.click',
                   '.download', '.stream', '.win', '.loan', '.men', '.top']

def extract_handcrafted_features(texts):
    """Extract 20 engineered features per email."""
    features = []
    for text in texts:
        t = str(text).lower()
        urls = URL_PATTERN.findall(t)
        words = t.split()
        chars = len(t)

        feat = [
            len(urls),                                                          # 0: url count
            1 if IP_URL_PATTERN.search(t) else 0,                              # 1: IP-based URL
            sum(1 for u in urls if any(td in u for td in SUSPICIOUS_TLDS)),    # 2: suspicious TLD
            sum(1 for w in URGENCY_WORDS if w in t),                           # 3: urgency score
            sum(1 for w in THREAT_WORDS if w in t),                            # 4: threat score
            sum(1 for w in REWARD_WORDS if w in t),                            # 5: reward score
            sum(1 for w in CREDENTIAL_WORDS if w in t),                        # 6: credential score
            sum(1 for b in BRAND_IMPERSONATION if b in t),                     # 7: brand impersonation
            t.count('!'),                                                       # 8: exclamation marks
            t.count('$'),                                                       # 9: dollar signs
            t.count('%'),                                                       # 10: percent signs
            sum(c.isupper() for c in text) / max(chars, 1),                    # 11: uppercase ratio
            sum(not c.isalnum() and not c.isspace() for c in t) / max(chars,1),# 12: special char ratio
            len(words),                                                         # 13: word count
            chars,                                                              # 14: char count
            sum(len(w) for w in words) / max(len(words), 1),                  # 15: avg word length
            1 if 'dear user' in t or 'dear customer' in t or 'dear valued' in t else 0, # 16: generic greeting
            1 if 'unsubscribe' in t or 'opt out' in t else 0,                 # 17: unsubscribe link (legit signal)
            1 if re.search(r'\d{4,}', t) else 0,                              # 18: contains long number
            min(t.count('click'), 10),                                         # 19: "click" count
        ]
        features.append(feat)
    return np.array(features, dtype=np.float32)


class HandcraftedTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return sp.csr_matrix(extract_handcrafted_features(X))


# ─────────────────────────────────────────────────────────────────────────────
# Model training
# ─────────────────────────────────────────────────────────────────────────────
def train_model():
    global pipeline, tfidf_vectorizer, MODEL_STATE

    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(base_dir, "phishing_email1.csv")

        print("Looking for CSV at:", csv_path)

        if not os.path.exists(csv_path):
            MODEL_STATE['error'] = f"CSV not found: {csv_path}"
            return


        print("📂 Loading dataset...")
        try:
            df = pd.read_csv(csv_path)
        except PermissionError:
            MODEL_STATE['error'] = "CSV file is locked. Close Excel or move the file."
            return
        except Exception as e:
            MODEL_STATE['error'] = str(e)
            return

        # Flexible column detection
        text_col = next((c for c in df.columns if c.lower() in ['text','body','email','message','content']), df.columns[0])
        label_col = next((c for c in df.columns if c.lower() in ['label','class','target','y','phishing']), df.columns[-1])

        df = df[[text_col, label_col]].dropna()
        df.columns = ['text', 'label']
        df['label'] = df['label'].astype(int)
        df['text'] = df['text'].astype(str).str.lower().str.strip()

        # Sample up to 20k for speed, keeping stratification
        if len(df) > 20000:
            df = df.groupby('label', group_keys=False).apply(
                lambda x: x.sample(min(len(x), 10000), random_state=42)
            ).reset_index(drop=True)

        phishing_count = int((df['label'] == 1).sum())
        legit_count    = int((df['label'] == 0).sum())
        print(f"   Loaded {len(df)} samples — {legit_count} legit, {phishing_count} phishing")

        X = df['text'].tolist()
        y = df['label'].tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # TF-IDF (unigrams + bigrams)
        tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True,
            min_df=2,
            analyzer='word',
            strip_accents='unicode',
        )

        combined = FeatureUnion([
            ('tfidf',       Pipeline([('tfidf', tfidf_vectorizer)])),
            ('handcrafted', Pipeline([('handcrafted', HandcraftedTransformer())])),
        ])

        clf = LogisticRegression(
            C=5.0,
            max_iter=5000,
            solver='lbfgs',
            class_weight='balanced',
            random_state=42,
        )

        pipeline = Pipeline([
            ('features', combined),
            ('clf', clf),
        ])

        print("🧠 Training model...")
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"   Trained in {elapsed:.1f}s")

        y_pred = pipeline.predict(X_test)
        acc  = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec  = float(recall_score(y_test, y_pred))
        f1   = float(f1_score(y_test, y_pred))
        cm   = confusion_matrix(y_test, y_pred).tolist()

        # Top phishing / legit words from LR coefficients
        tfidf_pipeline = pipeline.named_steps['features'].transformer_list[0][1]
        tfidf_vectorizer = tfidf_pipeline.named_steps['tfidf']
        vocab = tfidf_vectorizer.vocabulary_
        coefs = pipeline.named_steps['clf'].coef_[0][:len(vocab)]
        idx_to_word = {v: k for k, v in vocab.items()}
        top_phish = sorted(range(len(vocab)), key=lambda i: -coefs[i])[:30]
        top_legit = sorted(range(len(vocab)), key=lambda i: coefs[i])[:30]

        MODEL_STATE.update({
            "ready": True,
            "error": None,
            "accuracy":  round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall":    round(rec * 100, 2),
            "f1":        round(f1 * 100, 2),
            "train_size":    len(X_train),
            "test_size":     len(X_test),
            "total_samples": len(df),
            "phishing_count": phishing_count,
            "legit_count":    legit_count,
            "confusion":     cm,
            "trained_at":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "top_phishing_words": [idx_to_word[i] for i in top_phish],
            "top_legit_words":    [idx_to_word[i] for i in top_legit],
        })

        print(f"✅ Model ready — Accuracy: {acc*100:.1f}%  F1: {f1*100:.1f}%")

    except Exception as e:
        import traceback
        MODEL_STATE['error'] = str(e)
        print("❌ Training failed:", traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
# Prediction + explainability
# ─────────────────────────────────────────────────────────────────────────────
def analyze_email(subject: str, body: str) -> dict:
    if pipeline is None:
        return {'error': 'Model not ready yet'}
    
    text = (subject + ' ' + body).strip().lower()

    proba = pipeline.predict_proba([text])[0]
    prob_legit, prob_phish = float(proba[0]), float(proba[1])
    pred = int(np.argmax(proba))
    confidence = round(max(prob_legit, prob_phish) * 100, 1)

    verdict = 'PHISHING' if pred == 1 else 'LEGITIMATE'
    if pred == 1 and confidence < 72:
        verdict = 'SUSPICIOUS'

    # ── Per-token feature importance ─────────────────────────────────────────
    feature_union = pipeline.named_steps['features']
    tfidf_pipeline = dict(feature_union.transformer_list)['tfidf']
    tfidf_vectorizer = tfidf_pipeline.named_steps['tfidf']
    tfidf_vectorizer = tfidf_pipeline.named_steps['tfidf']
    vocab = tfidf_vectorizer.vocabulary_
    coefs = pipeline.named_steps['clf'].coef_[0]
    vec = tfidf_vectorizer.transform([text])
    token_scores = []
    cx = vec.tocoo()
    for i, v in zip(cx.col, cx.data):
        if i < len(coefs):
            score = float(coefs[i] * v)
            word  = {idx: tok for tok, idx in tfidf_vectorizer.vocabulary_.items()}.get(i, '')
            if word:
                token_scores.append((word, score))
    token_scores.sort(key=lambda x: -abs(x[1]))
    top_tokens = token_scores[:12]

    # ── Rule-based indicators ─────────────────────────────────────────────────
    indicators = []
    for kws, label, sev in [
        (URGENCY_WORDS,       'Urgency / pressure language',         'high'),
        (CREDENTIAL_WORDS,    'Credential harvesting attempt',        'high'),
        (['http://', '.xyz', '.tk', '.ml', 'bit.ly', 'tinyurl'],
                              'Suspicious or shortened URL',          'high'),
        (IP_URL_PATTERN.findall(text) if IP_URL_PATTERN.search(text) else [],
                              'IP-address URL (hides real domain)',   'high'),
        (THREAT_WORDS,        'Account threat / scare tactic',        'high'),
        (REWARD_WORDS,        'Prize / reward social engineering',    'medium'),
        (BRAND_IMPERSONATION, 'Brand impersonation detected',         'medium'),
        (['dear user','dear customer','dear valued','dear account'],
                              'Generic / impersonal salutation',      'low'),
        (['verify your email','confirm your email'],
                              'Email confirmation phishing pattern',  'medium'),
    ]:
        if isinstance(kws, list) and kws and any(k in text for k in kws):
            indicators.append({'text': label, 'severity': sev})

    # Special char analysis
    excl = text.count('!')
    if excl >= 3:
        indicators.append({'text': f'Excessive exclamation marks ({excl})', 'severity': 'medium'})
    urls = URL_PATTERN.findall(text)
    if len(urls) >= 3:
        indicators.append({'text': f'Multiple URLs embedded ({len(urls)})', 'severity': 'medium'})

    if not indicators:
        if pred == 1:
            indicators = [{'text': 'Subtle phishing patterns detected by ML model', 'severity': 'medium'}]
        else:
            indicators = [{'text': 'No significant threat indicators found', 'severity': 'low'}]

    # ── Risk dimension scores ─────────────────────────────────────────────────
    p = prob_phish
    risk = {
        'social_engineering': round(min(100, p * 90 + sum(1 for w in REWARD_WORDS if w in text) * 8)),
        'url_spoofing':       round(min(100, p * 70 + len(urls) * 15 + (20 if IP_URL_PATTERN.search(text) else 0))),
        'urgency_manipulation': round(min(100, p * 70 + sum(1 for w in URGENCY_WORDS if w in text) * 10)),
        'impersonation':      round(min(100, p * 75 + sum(1 for b in BRAND_IMPERSONATION if b in text) * 12)),
    }

    # ── Highlighted text ─────────────────────────────────────────────────────
    highlight_words = set()
    for kws, _, sev in [
        (URGENCY_WORDS, None, 'high'), (THREAT_WORDS, None, 'high'),
        (CREDENTIAL_WORDS, None, 'high'), (REWARD_WORDS, None, 'medium'),
        (BRAND_IMPERSONATION, None, 'medium'),
    ]:
        if isinstance(kws, list):
            for w in kws:
                if w in text:
                    highlight_words.add(w)

    # ── Summary ──────────────────────────────────────────────────────────────
    n_high = sum(1 for i in indicators if i['severity'] == 'high')
    n_med  = sum(1 for i in indicators if i['severity'] == 'medium')
    if verdict == 'LEGITIMATE':
        summary = (f"The model classified this email as legitimate with {confidence}% confidence "
                   f"(phishing probability: {round(prob_phish*100,1)}%). "
                   f"No significant threat patterns were identified. "
                   f"This email exhibits characteristics consistent with the legitimate emails in the training dataset.")
    elif verdict == 'SUSPICIOUS':
        summary = (f"The model flagged this email as suspicious with {confidence}% confidence. "
                   f"While not conclusively phishing, {n_high} high-severity and {n_med} medium-severity "
                   f"indicators were detected. Manual review is recommended before interacting with any links or attachments.")
    else:
        summary = (f"The model classified this email as phishing with {confidence}% confidence "
                   f"(phishing probability: {round(prob_phish*100,1)}%). "
                   f"Detected {n_high} high-severity and {n_med} medium-severity threat indicators. "
                   f"Do not click any links, download attachments, or provide personal information.")

    return {
        'verdict':    verdict,
        'confidence': confidence,
        'probabilities': {
            'legitimate': round(prob_legit * 100, 1),
            'phishing':   round(prob_phish * 100, 1),
        },
        'indicators':   indicators[:8],
        'risk_scores':  risk,
        'top_features': [
            {'token': t, 'score': round(s, 4), 'direction': 'phishing' if s > 0 else 'legitimate'}
            for t, s in top_tokens
        ],
        'highlight_words': list(highlight_words),
        'summary': summary,
        'analyzed_at': datetime.now().strftime("%H:%M:%S"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# HTML Template (embedded — single-file deployment)
# ─────────────────────────────────────────────────────────────────────────────
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>PhishGuard — AI Threat Analyzer</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne+Mono&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#07090e;--bg2:#0c1018;--bg3:#111722;--bg4:#161e2a;
  --border:#1a2535;--border2:#243348;
  --text:#dce8f5;--muted:#4a6278;--dim:#2a3d52;
  --accent:#3de8a0;--accent2:#00b4d8;--accent-glow:rgba(61,232,160,.15);
  --red:#ff4d6d;--red-bg:rgba(255,77,109,.08);--red-border:rgba(255,77,109,.3);
  --amber:#ffb830;--amber-bg:rgba(255,184,48,.08);--amber-border:rgba(255,184,48,.3);
  --green:#3de8a0;--green-bg:rgba(61,232,160,.08);--green-border:rgba(61,232,160,.3);
  --blue:#3eb5f1;
  --mono:'DM Mono',monospace;--sans:'DM Sans',sans-serif;--display:'Syne Mono',monospace;
}
body{font-family:var(--sans);background:var(--bg);color:var(--text);min-height:100vh;overflow-x:hidden}
::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:var(--bg2)}::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px}

/* Grid background */
.grid-bg{position:fixed;inset:0;background-image:linear-gradient(var(--border) 1px,transparent 1px),linear-gradient(90deg,var(--border) 1px,transparent 1px);background-size:48px 48px;opacity:.18;pointer-events:none;z-index:0}
.vignette{position:fixed;inset:0;background:radial-gradient(ellipse at center,transparent 40%,var(--bg) 100%);pointer-events:none;z-index:0}

/* Layout */
.app{position:relative;z-index:1;display:grid;grid-template-columns:340px 1fr;grid-template-rows:auto 1fr;min-height:100vh}
.topbar{grid-column:1/-1;display:flex;align-items:center;gap:16px;padding:16px 24px;border-bottom:1px solid var(--border);background:rgba(7,9,14,.85);backdrop-filter:blur(12px);position:sticky;top:0;z-index:100}
.sidebar{border-right:1px solid var(--border);background:var(--bg2);overflow-y:auto;display:flex;flex-direction:column;gap:0}
.main{overflow-y:auto;padding:24px;display:flex;flex-direction:column;gap:20px}

/* Topbar */
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{width:34px;height:34px;border:1px solid var(--accent);border-radius:7px;display:flex;align-items:center;justify-content:center;background:var(--accent-glow)}
.logo-icon svg{width:18px;height:18px}
.logo-name{font-family:var(--display);font-size:.95rem;color:var(--accent);letter-spacing:.08em}
.logo-sub{font-family:var(--mono);font-size:.62rem;color:var(--muted);letter-spacing:.06em}
.topbar-spacer{flex:1}
.model-pill{font-family:var(--mono);font-size:.6rem;padding:4px 10px;border:1px solid var(--border2);border-radius:4px;color:var(--muted);letter-spacing:.08em;display:flex;align-items:center;gap:6px}
.status-dot{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.dot-ok{background:var(--green);box-shadow:0 0 6px var(--green)}
.dot-loading{background:var(--amber);animation:blink 1s infinite}
.dot-error{background:var(--red)}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.2}}

/* Sidebar sections */
.sidebar-section{border-bottom:1px solid var(--border);padding:16px}
.section-title{font-family:var(--mono);font-size:.6rem;color:var(--muted);letter-spacing:.12em;text-transform:uppercase;margin-bottom:12px;display:flex;align-items:center;gap:6px}
.section-title::before{content:'';width:3px;height:3px;background:var(--accent2);border-radius:50%;flex-shrink:0}

/* Stats cards */
.stats-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.stat-card{background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:10px;text-align:center}
.stat-val{font-family:var(--display);font-size:1.15rem;line-height:1;margin-bottom:3px}
.stat-val.green{color:var(--green)}
.stat-val.blue{color:var(--blue)}
.stat-val.amber{color:var(--amber)}
.stat-lbl{font-family:var(--mono);font-size:.58rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase}

/* Confusion matrix */
.cm-grid{display:grid;grid-template-columns:auto 1fr 1fr;gap:3px;font-family:var(--mono);font-size:.65rem;align-items:center}
.cm-cell{background:var(--bg3);border:1px solid var(--border);border-radius:4px;padding:6px 8px;text-align:center;font-weight:500}
.cm-tp{color:var(--green);border-color:var(--green-border)}
.cm-tn{color:var(--green);border-color:var(--green-border)}
.cm-fp{color:var(--red);border-color:var(--red-border)}
.cm-fn{color:var(--red);border-color:var(--red-border)}
.cm-label{color:var(--muted);padding:4px 0;font-size:.58rem}

/* Top words */
.word-chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.word-chip{font-family:var(--mono);font-size:.6rem;padding:3px 8px;border-radius:3px;border:1px solid}
.chip-phish{background:var(--red-bg);border-color:var(--red-border);color:var(--red)}
.chip-legit{background:var(--green-bg);border-color:var(--green-border);color:var(--green)}

/* History */
.history-list{display:flex;flex-direction:column;gap:6px;max-height:220px;overflow-y:auto}
.history-item{background:var(--bg3);border:1px solid var(--border);border-radius:6px;padding:8px 10px;cursor:pointer;transition:border-color .18s}
.history-item:hover{border-color:var(--border2)}
.h-verdict{font-family:var(--mono);font-size:.6rem;font-weight:500;letter-spacing:.06em}
.h-verdict.phishing{color:var(--red)} .h-verdict.suspicious{color:var(--amber)} .h-verdict.legitimate{color:var(--green)}
.h-subject{font-size:.75rem;color:var(--text);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:3px 0}
.h-time{font-family:var(--mono);font-size:.58rem;color:var(--muted)}
.history-empty{font-family:var(--mono);font-size:.68rem;color:var(--dim);text-align:center;padding:20px 0}

/* Main input area */
.input-card{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:20px;display:flex;flex-direction:column;gap:14px}
.field-label{font-family:var(--mono);font-size:.62rem;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px;display:flex;align-items:center;gap:6px}
.field-label::before{content:'';width:3px;height:3px;background:var(--accent2);border-radius:50%;flex-shrink:0}
input[type=text],textarea{width:100%;background:var(--bg3);border:1px solid var(--border);color:var(--text);font-family:var(--sans);font-size:.88rem;padding:11px 13px;border-radius:7px;outline:none;transition:border-color .2s;resize:vertical}
input[type=text]:focus,textarea:focus{border-color:var(--accent2)}
textarea{min-height:160px;line-height:1.65}
input::placeholder,textarea::placeholder{color:var(--dim)}
.char-count{font-family:var(--mono);font-size:.58rem;color:var(--dim);text-align:right;margin-top:3px}

/* Highlighted preview */
.preview-wrap{background:var(--bg3);border:1px solid var(--border);border-radius:7px;padding:13px;font-size:.83rem;line-height:1.7;color:var(--muted);min-height:60px;display:none;word-break:break-word}
.preview-wrap.show{display:block}
mark.ph{background:rgba(255,77,109,.2);color:var(--red);border-radius:2px;padding:0 2px}
mark.md{background:rgba(255,184,48,.18);color:var(--amber);border-radius:2px;padding:0 2px}

/* Analyze button */
.analyze-btn{padding:13px 20px;background:transparent;border:1px solid var(--accent);color:var(--accent);font-family:var(--display);font-size:.82rem;letter-spacing:.1em;border-radius:7px;cursor:pointer;transition:all .2s;display:flex;align-items:center;justify-content:center;gap:10px;position:relative;overflow:hidden}
.analyze-btn::before{content:'';position:absolute;inset:0;background:var(--accent-glow);opacity:0;transition:opacity .2s}
.analyze-btn:hover:not(:disabled)::before{opacity:1}
.analyze-btn:hover:not(:disabled){box-shadow:0 0 20px rgba(61,232,160,.2)}
.analyze-btn:disabled{opacity:.35;cursor:not-allowed}
.scan-bar{position:absolute;top:0;left:-100%;right:100%;height:100%;background:linear-gradient(90deg,transparent,rgba(61,232,160,.15),transparent);animation:scanslide 1.5s linear infinite;display:none}
.scanning .scan-bar{display:block}
@keyframes scanslide{0%{left:-100%;right:100%}100%{left:100%;right:-100%}}
.btn-spinner{width:13px;height:13px;border:2px solid rgba(61,232,160,.3);border-top-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite;display:none}
@keyframes spin{to{transform:rotate(360deg)}}
.loading .btn-spinner{display:block}
.loading .btn-label{display:none}
.loading .btn-icon{display:none}

/* Samples */
.samples-row{display:flex;flex-wrap:wrap;gap:7px}
.sample-chip{font-family:var(--mono);font-size:.62rem;padding:5px 11px;background:var(--bg3);border:1px solid var(--border);border-radius:4px;color:var(--muted);cursor:pointer;transition:all .18s;white-space:nowrap}
.sample-chip:hover{border-color:var(--border2);color:var(--text)}
.chip-p:hover{border-color:var(--red-border);color:var(--red)}
.chip-l:hover{border-color:var(--green-border);color:var(--green)}

/* Result card */
.result-card{background:var(--bg2);border:1px solid var(--border);border-radius:10px;overflow:hidden;display:none}
.result-card.show{display:block;animation:fadein .35s ease}
@keyframes fadein{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}

/* Verdict header */
.verdict-header{display:flex;align-items:center;gap:16px;padding:18px 20px;border-bottom:1px solid var(--border)}
.verdict-header.phishing{background:var(--red-bg);border-bottom-color:var(--red-border)}
.verdict-header.legitimate{background:var(--green-bg);border-bottom-color:var(--green-border)}
.verdict-header.suspicious{background:var(--amber-bg);border-bottom-color:var(--amber-border)}
.verdict-icon{width:42px;height:42px;border-radius:8px;border:1px solid;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.verdict-icon.phishing{background:var(--red-bg);border-color:var(--red-border)}
.verdict-icon.legitimate{background:var(--green-bg);border-color:var(--green-border)}
.verdict-icon.suspicious{background:var(--amber-bg);border-color:var(--amber-border)}
.verdict-icon svg{width:20px;height:20px}
.verdict-label{font-family:var(--mono);font-size:.62rem;letter-spacing:.12em;text-transform:uppercase;margin-bottom:3px}
.verdict-label.phishing{color:var(--red)} .verdict-label.legitimate{color:var(--green)} .verdict-label.suspicious{color:var(--amber)}
.verdict-name{font-family:var(--display);font-size:1.1rem}
.verdict-name.phishing{color:var(--red)} .verdict-name.legitimate{color:var(--green)} .verdict-name.suspicious{color:var(--amber)}
.conf-wrap{margin-left:auto;text-align:right}
.conf-num{font-family:var(--display);font-size:2rem;line-height:1}
.conf-num.phishing{color:var(--red)} .conf-num.legitimate{color:var(--green)} .conf-num.suspicious{color:var(--amber)}
.conf-lbl{font-family:var(--mono);font-size:.58rem;color:var(--muted);letter-spacing:.08em;margin-top:2px}

/* Confidence bar */
.conf-bar-wrap{padding:0 20px}
.conf-track{height:3px;background:var(--border);overflow:hidden}
.conf-fill{height:100%;width:0%;transition:width 1.2s cubic-bezier(.4,0,.2,1)}
.conf-fill.phishing{background:var(--red)} .conf-fill.legitimate{background:var(--green)} .conf-fill.suspicious{background:var(--amber)}

/* Body grid */
.result-body{padding:16px 20px;display:flex;flex-direction:column;gap:14px}
.result-grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.result-grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
.rcard{background:var(--bg3);border:1px solid var(--border);border-radius:7px;padding:13px}
.rcard-label{font-family:var(--mono);font-size:.58rem;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;margin-bottom:10px;display:flex;align-items:center;gap:5px}
.rcard-label::before{content:'';width:3px;height:3px;background:var(--accent2);border-radius:50%;flex-shrink:0}

/* Prob cards */
.prob-cards{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.prob-card{background:var(--bg3);border:1px solid var(--border);border-radius:7px;padding:12px;text-align:center}
.prob-num{font-family:var(--display);font-size:1.5rem;line-height:1;margin-bottom:3px}
.prob-num.green{color:var(--green)} .prob-num.red{color:var(--red)}
.prob-lbl{font-family:var(--mono);font-size:.58rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase}

/* Indicators */
.ind-list{list-style:none;display:flex;flex-direction:column;gap:7px}
.ind-item{display:flex;align-items:flex-start;gap:8px;font-size:.8rem;line-height:1.45}
.ind-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;margin-top:4px}
.ind-dot.high{background:var(--red)} .ind-dot.medium{background:var(--amber)} .ind-dot.low{background:var(--muted)}

/* Risk meters */
.risk-row{display:flex;flex-direction:column;gap:4px;margin-bottom:8px}
.risk-top{display:flex;justify-content:space-between;font-family:var(--mono);font-size:.65rem;color:var(--muted);margin-bottom:3px}
.risk-pct{color:var(--text)}
.risk-track{height:3px;background:var(--border);border-radius:2px;overflow:hidden}
.risk-fill{height:100%;border-radius:2px;width:0%;transition:width .9s cubic-bezier(.4,0,.2,1)}
.rf-social{background:var(--red)} .rf-url{background:var(--amber)} .rf-urgency{background:#c084fc} .rf-imp{background:#fb923c}

/* Feature importance */
.feat-list{display:flex;flex-direction:column;gap:5px}
.feat-row{display:flex;align-items:center;gap:8px}
.feat-token{font-family:var(--mono);font-size:.65rem;width:110px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.feat-token.phishing{color:var(--red)} .feat-token.legitimate{color:var(--green)}
.feat-bar-wrap{flex:1;height:4px;background:var(--border);border-radius:2px;overflow:hidden}
.feat-bar{height:100%;border-radius:2px;transition:width .7s ease}
.feat-bar.phishing{background:var(--red)} .feat-bar.legitimate{background:var(--green)}
.feat-score{font-family:var(--mono);font-size:.58rem;color:var(--muted);min-width:36px;text-align:right}

/* Summary */
.summary-box{background:var(--bg3);border:1px solid var(--border);border-radius:7px;padding:13px;font-size:.83rem;line-height:1.75;color:var(--muted);border-left:3px solid}
.summary-box.phishing{border-left-color:var(--red)}
.summary-box.legitimate{border-left-color:var(--green)}
.summary-box.suspicious{border-left-color:var(--amber)}
.summary-box strong{color:var(--text);font-weight:500}

/* Export button */
.export-btn{font-family:var(--mono);font-size:.65rem;padding:6px 14px;background:transparent;border:1px solid var(--border2);border-radius:5px;color:var(--muted);cursor:pointer;transition:all .18s;align-self:flex-start}
.export-btn:hover{border-color:var(--accent2);color:var(--accent2)}

/* Error */
.error-banner{background:var(--red-bg);border:1px solid var(--red-border);border-radius:7px;padding:11px 14px;color:var(--red);font-family:var(--mono);font-size:.73rem;display:none}
.error-banner.show{display:block}

/* Loading skeleton */
.skeleton{background:linear-gradient(90deg,var(--bg3) 25%,var(--bg4) 50%,var(--bg3) 75%);background-size:200% 100%;animation:shimmer 1.2s infinite;border-radius:4px;height:14px;margin-bottom:8px}
@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}

@media(max-width:900px){.app{grid-template-columns:1fr}.sidebar{display:none}}
</style>
</head>
<body>
<div class="grid-bg"></div>
<div class="vignette"></div>
<div class="app">

<!-- ══ TOP BAR ══════════════════════════════════════════════════════════════ -->
<header class="topbar">
  <div class="logo">
    <div class="logo-icon">
      <svg viewBox="0 0 24 24" fill="none" stroke="#3de8a0" stroke-width="1.5"><path d="M12 2L4 6v6c0 5.25 3.5 10.15 8 11.35C16.5 22.15 20 17.25 20 12V6L12 2z"/><path d="M9 12l2 2 4-4" stroke-linecap="round" stroke-linejoin="round"/></svg>
    </div>
    <div>
      <div class="logo-name">PHISHGUARD</div>
      <div class="logo-sub">AI Phishing Detection System</div>
    </div>
  </div>
  <div class="topbar-spacer"></div>
  <div class="model-pill">
    <span class="status-dot dot-loading" id="top-dot"></span>
    <span id="top-status">Initializing model…</span>
  </div>
</header>

<!-- ══ SIDEBAR ══════════════════════════════════════════════════════════════ -->
<aside class="sidebar">

  <!-- Model stats -->
  <div class="sidebar-section">
    <div class="section-title">Model Performance</div>
    <div class="stats-grid" id="stats-grid">
      <div class="stat-card"><div class="stat-val green" id="s-acc">—</div><div class="stat-lbl">Accuracy</div></div>
      <div class="stat-card"><div class="stat-val blue" id="s-f1">—</div><div class="stat-lbl">F1 Score</div></div>
      <div class="stat-card"><div class="stat-val amber" id="s-prec">—</div><div class="stat-lbl">Precision</div></div>
      <div class="stat-card"><div class="stat-val green" id="s-rec">—</div><div class="stat-lbl">Recall</div></div>
    </div>
    <div style="margin-top:10px">
      <div class="section-title" style="margin-bottom:6px">Dataset Split</div>
      <div style="font-family:var(--mono);font-size:.62rem;color:var(--muted);line-height:2">
        <div>Total: <span id="s-total" style="color:var(--text)">—</span></div>
        <div>Train: <span id="s-train" style="color:var(--text)">—</span> &nbsp;·&nbsp; Test: <span id="s-test" style="color:var(--text)">—</span></div>
        <div>Phishing: <span id="s-phish" style="color:var(--red)">—</span> &nbsp;·&nbsp; Legit: <span id="s-legit" style="color:var(--green)">—</span></div>
        <div>Trained: <span id="s-time" style="color:var(--text)">—</span></div>
      </div>
    </div>
  </div>

  <!-- Confusion matrix -->
  <div class="sidebar-section">
    <div class="section-title">Confusion Matrix</div>
    <div class="cm-grid">
      <div></div>
      <div class="cm-label" style="text-align:center">Pred Legit</div>
      <div class="cm-label" style="text-align:center">Pred Phish</div>
      <div class="cm-label">Actual Legit</div>
      <div class="cm-cell cm-tn" id="cm-tn">—</div>
      <div class="cm-cell cm-fp" id="cm-fp">—</div>
      <div class="cm-label">Actual Phish</div>
      <div class="cm-cell cm-fn" id="cm-fn">—</div>
      <div class="cm-cell cm-tp" id="cm-tp">—</div>
    </div>
  </div>

  <!-- Top indicator words -->
  <div class="sidebar-section">
    <div class="section-title">Top Phishing Tokens</div>
    <div class="word-chips" id="phish-words"></div>
    <div class="section-title" style="margin-top:12px">Top Legit Tokens</div>
    <div class="word-chips" id="legit-words"></div>
  </div>

  <!-- History -->
  <div class="sidebar-section" style="flex:1">
    <div class="section-title">Analysis History</div>
    <div class="history-list" id="history-list">
      <div class="history-empty">No analyses yet</div>
    </div>
  </div>

</aside>

<!-- ══ MAIN ═════════════════════════════════════════════════════════════════ -->
<main class="main">

  <!-- Sample emails -->
  <div>
    <div class="field-label" style="margin-bottom:8px">Quick Test Samples</div>
    <div class="samples-row">
      <button class="sample-chip chip-p" onclick="load('ph1')">⚠ Account Suspended</button>
      <button class="sample-chip chip-p" onclick="load('ph2')">⚠ Prize Winner</button>
      <button class="sample-chip chip-p" onclick="load('ph3')">⚠ IT Dept Fake</button>
      <button class="sample-chip chip-p" onclick="load('ph4')">⚠ Bank Security Alert</button>
      <button class="sample-chip chip-l" onclick="load('lg1')">✓ Newsletter</button>
      <button class="sample-chip chip-l" onclick="load('lg2')">✓ Meeting Invite</button>
    </div>
  </div>

  <!-- Input card -->
  <div class="input-card">
    <div>
      <div class="field-label">Email Subject</div>
      <input type="text" id="subj" placeholder="Paste or type the email subject…" oninput="updatePreview()">
    </div>
    <div>
      <div class="field-label">Email Body</div>
      <textarea id="body" rows="7" placeholder="Paste the full email body here…" oninput="updatePreview();updateCount()"></textarea>
      <div class="char-count"><span id="char-count">0</span> chars · <span id="word-count">0</span> words</div>
    </div>

    <!-- Highlighted preview -->
    <div>
      <div class="field-label">Threat Pattern Preview <span style="color:var(--dim);font-size:.55rem;margin-left:4px">(highlighted keywords)</span></div>
      <div class="preview-wrap" id="preview"></div>
    </div>

    <div style="display:flex;gap:10px;align-items:center">
      <button class="analyze-btn" id="analyze-btn" onclick="analyze()" style="flex:1">
        <div class="scan-bar"></div>
        <svg class="btn-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
        <span class="btn-label">ANALYZE EMAIL</span>
        <div class="btn-spinner"></div>
      </button>
      <button class="export-btn" id="export-btn" onclick="exportResult()" style="display:none">↓ Export JSON</button>
    </div>
  </div>

  <!-- Error -->
  <div class="error-banner" id="err"></div>

  <!-- Result card -->
  <div class="result-card" id="result-card">

    <!-- Verdict header -->
    <div class="verdict-header" id="vh">
      <div class="verdict-icon" id="vi">
        <svg id="verdict-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"></svg>
      </div>
      <div>
        <div class="verdict-label" id="vl">—</div>
        <div class="verdict-name" id="vn">—</div>
      </div>
      <div class="conf-wrap">
        <div class="conf-num" id="conf-num">—</div>
        <div class="conf-lbl">MODEL CONFIDENCE</div>
      </div>
    </div>

    <!-- Confidence bar -->
    <div class="conf-bar-wrap"><div class="conf-track"><div class="conf-fill" id="conf-fill"></div></div></div>

    <!-- Body -->
    <div class="result-body">

      <!-- Probabilities -->
      <div class="prob-cards">
        <div class="prob-card"><div class="prob-num green" id="prob-legit">—</div><div class="prob-lbl">Legitimate Probability</div></div>
        <div class="prob-card"><div class="prob-num red" id="prob-phish">—</div><div class="prob-lbl">Phishing Probability</div></div>
      </div>

      <!-- Indicators + Risk -->
      <div class="result-grid2">
        <div class="rcard">
          <div class="rcard-label">Threat Indicators</div>
          <ul class="ind-list" id="ind-list"></ul>
        </div>
        <div class="rcard">
          <div class="rcard-label">Risk Breakdown</div>
          <div id="risk-meters"></div>
        </div>
      </div>

      <!-- Feature importance -->
      <div class="rcard">
        <div class="rcard-label">ML Feature Contributions &nbsp;<span style="color:var(--dim);font-size:.55rem">(tokens driving this prediction)</span></div>
        <div class="feat-list" id="feat-list"></div>
      </div>

      <!-- Summary -->
      <div class="summary-box" id="summary-box"></div>

      <!-- Export -->
      <button class="export-btn" onclick="exportResult()">↓ Export Full Result as JSON</button>

    </div>
  </div>

</main>
</div>

<script>
const SAMPLES = {
  ph1:{ subj:'URGENT: Your account has been suspended — verify immediately', body:'Dear Valued Customer,\n\nWe have detected suspicious activity on your account and it has been temporarily suspended for security reasons.\n\nYou must verify your identity within 24 HOURS or your account will be permanently deleted.\n\nClick here to verify: http://secure-banking-update.xyz/login?token=abc123\n\nIf you do not act immediately, you will lose access to all your funds.\n\nSincerely,\nSecurity Team' },
  ph2:{ subj:"Congratulations! You've won a $1,000 Amazon Gift Card!", body:'You have been randomly selected from millions of users to receive a $1,000 Amazon Gift Card!\n\nTo claim your prize, click the link below and provide your shipping address and credit card number for verification.\n\nCLAIM NOW: http://free-prize-winner.net/claim?id=98745\n\nOffer expires in 2 hours! Act fast!\n\n— Amazon Rewards Team' },
  ph3:{ subj:'IT Department: Mandatory password reset required by EOD', body:'All employees must reset their network passwords by end of day today due to a critical security breach detected this morning.\n\nFailure to comply will result in your account being locked out of all company systems.\n\nReset your password here: http://company-it-helpdesk.info/reset\n\nThis is a mandatory requirement from IT Security. Do not ignore this message.\n\n— IT Department' },
  ph4:{ subj:'Important: Unusual sign-in activity detected on your bank account', body:'Dear Account Holder,\n\nOur fraud detection system has flagged unusual login activity on your account from an unrecognized device in a foreign location.\n\nTo protect your account, please verify your identity immediately by entering your banking credentials here:\n\nhttp://secure-bankportal-verify.com/auth\n\nIf you do not verify within 12 hours, your account will be frozen.\n\nBank Security Team' },
  lg1:{ subj:'Your monthly newsletter — AI Research Digest, April 2026', body:'Hi there,\n\nHere is your curated roundup of this month top AI research papers and industry news.\n\nHighlights:\n- New findings in transformer architecture efficiency\n- Open-source LLM benchmarks updated\n- Upcoming NeurIPS 2026 deadlines\n\nYou can manage your subscription preferences at the bottom of this email.\n\nBest regards,\nThe Editorial Team\nAI Research Digest' },
  lg2:{ subj:'Team sync — Thursday 3 PM, Conference Room B', body:'Hi everyone,\n\nJust a reminder about our weekly team sync this Thursday at 3 PM in Conference Room B.\n\nAgenda:\n1. Sprint progress update\n2. Blocker discussion  \n3. Upcoming release deadline review\n\nIf you cannot make it in person, the Zoom link is in the calendar invite as usual.\n\nThanks,\nRahul' },
};

const HIGHLIGHT_PHRASES = [
  'urgent','immediately','asap','act now','expire','last chance','hurry',
  'suspended','blocked','locked','unauthorized','security breach','compromised',
  'winner','won','prize','reward','gift card','lottery','free','congratulations',
  'verify','confirm','password','credential','login','credit card','bank account',
  'paypal','amazon','microsoft','apple','google','netflix','chase','irs',
  'click here','http://','www.'
];

let lastResult = null;
let history = [];

function load(key) {
  const s = SAMPLES[key];
  document.getElementById('subj').value = s.subj;
  document.getElementById('body').value = s.body;
  updatePreview(); updateCount();
}

function updateCount() {
  const t = document.getElementById('body').value;
  document.getElementById('char-count').textContent = t.length;
  document.getElementById('word-count').textContent = t.trim() ? t.trim().split(/\s+/).length : 0;
}

function updatePreview() {
  const body = document.getElementById('body').value;
  const prev = document.getElementById('preview');
  if (!body.trim()) { prev.classList.remove('show'); return; }
  prev.classList.add('show');
  let html = body.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  HIGHLIGHT_PHRASES.forEach(p => {
    const safe = p.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
    const high = p === 'http://' || p === 'www.' ? 'ph' : 'md';
    html = html.replace(new RegExp(safe,'gi'), m => `<mark class="${high}">${m}</mark>`);
  });
  prev.innerHTML = html.replace(/\n/g,'<br>');
}

async function analyze() {
  const subj = document.getElementById('subj').value.trim();
  const body = document.getElementById('body').value.trim();
  const errEl = document.getElementById('err');
  if (!subj && !body) { errEl.textContent='Please enter email content to analyze.'; errEl.classList.add('show'); return; }
  errEl.classList.remove('show');

  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.classList.add('loading','scanning');

  try {
    const res = await fetch('/predict', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({subject:subj, body})
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    lastResult = { subject: subj, ...data };
    renderResult(data, subj);
    addHistory(subj || body.slice(0,40), data);
  } catch(e) {
    errEl.textContent = e.message;
    errEl.classList.add('show');
  } finally {
    btn.disabled = false;
    btn.classList.remove('loading','scanning');
  }
}

function renderResult(d, subj) {
  const v = d.verdict;
  const cls = v.toLowerCase();
  const labels = { PHISHING:'Phishing Detected', LEGITIMATE:'Legitimate Email', SUSPICIOUS:'Suspicious Activity' };
  const icons = {
    PHISHING:'<path d="M12 9v4M12 17h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>',
    LEGITIMATE:'<path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    SUSPICIOUS:'<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'
  };
  const conf = d.confidence;

  // Header
  ['vh','vi','vl','vn','conf-num','conf-fill'].forEach(id => {
    const el = document.getElementById(id);
    el.className = el.className.replace(/phishing|legitimate|suspicious/g,'').trim() + ' ' + cls;
  });
  document.getElementById('verdict-svg').innerHTML = icons[v] || icons.SUSPICIOUS;
  document.getElementById('vl').textContent = v;
  document.getElementById('vn').textContent = labels[v] || v;
  document.getElementById('conf-num').textContent = conf.toFixed(1) + '%';
  setTimeout(() => { document.getElementById('conf-fill').style.width = conf + '%'; }, 100);

  // Probs
  const p = d.probabilities || {};
  document.getElementById('prob-legit').textContent = (p.legitimate ?? '—') + (p.legitimate != null ? '%' : '');
  document.getElementById('prob-phish').textContent = (p.phishing ?? '—') + (p.phishing != null ? '%' : '');

  // Indicators
  const inds = d.indicators || [];
  document.getElementById('ind-list').innerHTML = inds.length
    ? inds.map(i => `<li class="ind-item"><span class="ind-dot ${i.severity}"></span><span>${i.text}</span></li>`).join('')
    : '<li class="ind-item"><span class="ind-dot low"></span><span>No significant indicators</span></li>';

  // Risk meters
  const risk = d.risk_scores || {};
  const riskDef = [
    {k:'social_engineering',l:'Social Engineering',c:'social'},
    {k:'url_spoofing',l:'URL Spoofing',c:'url'},
    {k:'urgency_manipulation',l:'Urgency Cues',c:'urgency'},
    {k:'impersonation',l:'Impersonation',c:'imp'},
  ];
  document.getElementById('risk-meters').innerHTML = riskDef.map(r => {
    const pct = Math.min(100, Math.max(0, parseInt(risk[r.k]) || 0));
    return `<div class="risk-row"><div class="risk-top"><span>${r.l}</span><span class="risk-pct" id="rp-${r.c}">${pct}%</span></div><div class="risk-track"><div class="risk-fill rf-${r.c}" id="rf-${r.c}"></div></div></div>`;
  }).join('');
  setTimeout(() => {
    riskDef.forEach(r => {
      const pct = Math.min(100, Math.max(0, parseInt(risk[r.k]) || 0));
      const el = document.getElementById(`rf-${r.c}`);
      if (el) el.style.width = pct + '%';
    });
  }, 80);

  // Feature importance
  const feats = d.top_features || [];
  const maxAbs = Math.max(...feats.map(f => Math.abs(f.score)), 0.001);
  document.getElementById('feat-list').innerHTML = feats.length
    ? feats.map(f => {
        const barW = Math.round(Math.abs(f.score) / maxAbs * 100);
        return `<div class="feat-row">
          <span class="feat-token ${f.direction}">${f.token}</span>
          <div class="feat-bar-wrap"><div class="feat-bar ${f.direction}" style="width:${barW}%"></div></div>
          <span class="feat-score">${f.score > 0 ? '+' : ''}${f.score.toFixed(3)}</span>
        </div>`;
      }).join('')
    : '<div style="font-family:var(--mono);font-size:.65rem;color:var(--dim)">No feature data available</div>';

  // Summary
  const sb = document.getElementById('summary-box');
  sb.className = `summary-box ${cls}`;
  sb.innerHTML = (d.summary || '').replace(/\b(phishing|malicious|suspicious|threat)\b/gi,'<strong>$1</strong>').replace(/\b(legitimate|safe)\b/gi,'<strong>$1</strong>');

  document.getElementById('result-card').className = 'result-card show';
  document.getElementById('export-btn').style.display = 'inline-flex';
  document.getElementById('result-card').scrollIntoView({behavior:'smooth', block:'start'});
}

function addHistory(subject, data) {
  history.unshift({ subject, verdict: data.verdict, confidence: data.confidence, time: data.analyzed_at });
  if (history.length > 15) history.pop();
  const el = document.getElementById('history-list');
  el.innerHTML = history.map((h,i) => `
    <div class="history-item" onclick="reloadHistory(${i})">
      <div class="h-verdict ${h.verdict.toLowerCase()}">${h.verdict} · ${h.confidence}%</div>
      <div class="h-subject">${h.subject}</div>
      <div class="h-time">${h.time}</div>
    </div>`).join('');
}

function reloadHistory(i) {
  const h = history[i];
  if (h) document.getElementById('subj').value = h.subject;
}

function exportResult() {
  if (!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult, null, 2)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `phishguard_${lastResult.verdict}_${Date.now()}.json`;
  a.click();
}

// Fetch model stats
async function loadStats() {
  try {
    const r = await fetch('/stats');
    const d = await r.json();
    if (d.ready) {
      document.getElementById('s-acc').textContent  = d.accuracy  + '%';
      document.getElementById('s-f1').textContent   = d.f1        + '%';
      document.getElementById('s-prec').textContent = d.precision + '%';
      document.getElementById('s-rec').textContent  = d.recall    + '%';
      document.getElementById('s-total').textContent = d.total_samples.toLocaleString();
      document.getElementById('s-train').textContent = d.train_size.toLocaleString();
      document.getElementById('s-test').textContent  = d.test_size.toLocaleString();
      document.getElementById('s-phish').textContent = d.phishing_count.toLocaleString();
      document.getElementById('s-legit').textContent = d.legit_count.toLocaleString();
      document.getElementById('s-time').textContent  = d.trained_at;
      // Confusion matrix: [[TN,FP],[FN,TP]]
      const cm = d.confusion;
      document.getElementById('cm-tn').textContent = cm[0][0].toLocaleString();
      document.getElementById('cm-fp').textContent = cm[0][1].toLocaleString();
      document.getElementById('cm-fn').textContent = cm[1][0].toLocaleString();
      document.getElementById('cm-tp').textContent = cm[1][1].toLocaleString();
      // Top words
      document.getElementById('phish-words').innerHTML = (d.top_phishing_words||[]).slice(0,15).map(w => `<span class="word-chip chip-phish">${w}</span>`).join('');
      document.getElementById('legit-words').innerHTML = (d.top_legit_words||[]).slice(0,15).map(w => `<span class="word-chip chip-legit">${w}</span>`).join('');
      document.getElementById('top-dot').className = 'status-dot dot-ok';
      document.getElementById('top-status').textContent = `TF-IDF + LR · Acc ${d.accuracy}% · ${d.total_samples.toLocaleString()} samples`;
    } else if (d.error) {
      document.getElementById('top-dot').className = 'status-dot dot-error';
      document.getElementById('top-status').textContent = 'Model error: ' + d.error;
    } else {
      setTimeout(loadStats, 1500);
    }
  } catch { setTimeout(loadStats, 10000); }
}

// Keyboard shortcut: Ctrl+Enter
document.addEventListener('keydown', e => { if ((e.ctrlKey||e.metaKey) && e.key==='Enter') analyze(); });

loadStats();
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if not MODEL_STATE['ready']:
        return jsonify({'error': 'Model not ready yet. Please wait a moment.'}), 503
    data    = request.get_json(force=True)
    subject = str(data.get('subject', ''))
    body    = str(data.get('body', ''))
    if not subject.strip() and not body.strip():
        return jsonify({'error': 'No email content provided.'}), 400
    result = analyze_email(subject, body)
    if 'error' in result:
        return jsonify(result), 503
    ANALYSIS_HISTORY.append({'subject': subject[:80], **result})
    return jsonify(result)

@app.route('/stats')
def stats():
    return jsonify(MODEL_STATE)

@app.route('/history')
def history():
    return jsonify(ANALYSIS_HISTORY[-20:])


# ─────────────────────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Train in background so Flask starts immediately
    t = threading.Thread(target=train_model, daemon=True)
    t.start()

    PORT = 5000
    print("=" * 55)
    print("  PhishGuard — AI Phishing Detection System")
    print("=" * 55)
    print(f"  URL  :  http://localhost:{PORT}")
    print(f"  CSV  :  `phishing_email`.csv (same directory)")
    print(f"  Stop :  Ctrl+C")
    print("=" * 55)

    # Auto-open browser after short delay
    def open_browser():
        time.sleep(1.5)
        webbrowser.open(f'http://localhost:{PORT}')
    threading.Thread(target=open_browser, daemon=True).start()

    app.run(host='0.0.0.0', port=PORT, debug=False, use_reloader=False)
