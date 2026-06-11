import html
import re
from urllib.parse import urlparse
from pathlib import Path

import jieba


BASE_DIR = Path(__file__).resolve().parent
STOPWORDS_PATH = BASE_DIR / "stopwords.txt"

KEEP_WORDS = {"中奖", "贷款", "发票", "链接", "提现", "验证码"}
SHORT_LINK_DOMAINS = {
    "t.cn",
    "bit.ly",
    "goo.gl",
    "tinyurl.com",
    "is.gd",
    "ow.ly",
    "dwz.cn",
}


def normalize_domain(domain: str) -> str:
    domain = domain.lower().strip()
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def domain_token(domain: str) -> str:
    normalized = normalize_domain(domain)
    safe = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    return f"domain_{safe}" if safe else "链接"


def extract_domains(text: str) -> list[str]:
    domains: list[str] = []
    for match in re.finditer(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+;=%-]+|www\.[A-Za-z0-9._~:/?#\[\]@!$&'()*+;=%-]+", str(text), flags=re.IGNORECASE):
        url = match.group(0)
        try:
            parsed = urlparse(url if url.startswith(("http://", "https://")) else f"http://{url}")
        except ValueError:
            continue
        if parsed.netloc:
            domains.append(normalize_domain(parsed.netloc))
    return domains


def replace_url_with_domain_token(match: re.Match[str]) -> str:
    url = match.group(0)
    try:
        parsed = urlparse(url if url.startswith(("http://", "https://")) else f"http://{url}")
    except ValueError:
        return " 链接 "
    domain = normalize_domain(parsed.netloc)
    if not domain:
        return " 链接 "
    if domain in SHORT_LINK_DOMAINS:
        return f" 短链接 {domain_token(domain)} "
    return f" {domain_token(domain)} "


def load_stopwords(path: Path = STOPWORDS_PATH) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(
        r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+;=%-]+|www\.[A-Za-z0-9._~:/?#\[\]@!$&'()*+;=%-]+",
        replace_url_with_domain_token,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " 邮箱 ", text)
    text = re.sub(r"\d{5,}", " 数字 ", text)
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9_]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text: str, stopwords: set[str] | None = None) -> str:
    stopwords = stopwords if stopwords is not None else load_stopwords()
    cleaned = clean_text(text)
    tokens = []
    for token in jieba.cut(cleaned):
        token = token.strip()
        if not token:
            continue
        if token in KEEP_WORDS or token not in stopwords:
            tokens.append(token)
    return " ".join(tokens)
