from pathlib import Path

import joblib

from baseline import keyword_score
from preprocess import extract_domains, load_stopwords, tokenize_text


BASE_DIR = Path(__file__).resolve().parent
NB_MODEL_PATH = BASE_DIR / "models" / "nb_model.joblib"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.joblib"

DEFAULT_SPAM_THRESHOLD = 0.9
SUSPICIOUS_THRESHOLD = 0.4
MIN_EFFECTIVE_FEATURES = 2
MIN_TEXT_LENGTH = 12
TRUSTED_DOMAINS = {
    "sjtu.edu.cn",
    "jwc.sjtu.edu.cn",
    "wj.sjtu.edu.cn",
    "play.0ops.sjtu.cn",
}


def is_trusted_domain(domain: str) -> bool:
    return any(domain == trusted or domain.endswith(f".{trusted}") for trusted in TRUSTED_DOMAINS)


def risk_level(spam_probability: float) -> str:
    if spam_probability < SUSPICIOUS_THRESHOLD:
        return "低风险"
    if spam_probability < DEFAULT_SPAM_THRESHOLD:
        return "中风险，建议人工确认"
    return "高风险"


def load_artifacts():
    if not NB_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError("Model files not found. Run `python train.py` first.")
    return joblib.load(NB_MODEL_PATH), joblib.load(VECTORIZER_PATH)


def predict_email(text: str, spam_threshold: float = DEFAULT_SPAM_THRESHOLD) -> dict[str, object]:
    if not text.strip():
        return {
            "label": "请输入邮件内容",
            "spam_probability": 0.0,
            "raw_spam_probability": 0.0,
            "risk": "无",
            "keywords": [],
            "effective_features": 0,
            "trusted_domains": [],
        }

    model, vectorizer = load_artifacts()
    stopwords = load_stopwords()
    processed = tokenize_text(text, stopwords)
    features = vectorizer.transform([processed])
    effective_features = int(features.getnnz())
    raw_spam_probability = float(model.predict_proba(features)[0][1])
    domains = extract_domains(text)
    trusted_domains = [domain for domain in domains if is_trusted_domain(domain)]
    spam_probability = raw_spam_probability
    if trusted_domains:
        spam_probability = max(0.0, spam_probability - 0.25)

    if len(text.strip()) < MIN_TEXT_LENGTH or effective_features < MIN_EFFECTIVE_FEATURES:
        label = "证据不足，建议人工确认"
        risk = "证据不足"
    elif spam_probability >= spam_threshold:
        label = "疑似垃圾邮件 (Spam)"
        risk = risk_level(spam_probability)
    elif spam_probability >= SUSPICIOUS_THRESHOLD:
        label = "可疑邮件，建议人工确认"
        risk = risk_level(spam_probability)
    else:
        label = "正常邮件 (Ham)"
        risk = risk_level(spam_probability)
    _, hits = keyword_score(text)

    return {
        "label": label,
        "spam_probability": spam_probability,
        "raw_spam_probability": raw_spam_probability,
        "risk": risk,
        "keywords": hits[:10],
        "effective_features": effective_features,
        "trusted_domains": trusted_domains,
    }
