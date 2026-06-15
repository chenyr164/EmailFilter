import re
from dataclasses import dataclass

from preprocess import extract_domains


@dataclass(frozen=True)
class RuleHit:
    name: str
    weight: float
    evidence: str


HIGH_RISK_PATTERNS = [
    ("刷单兼职", 0.45, ["刷单", "兼职"]),
    ("点赞返佣", 0.35, ["点赞", "报酬"]),
    ("保底日薪", 0.35, ["保底", "日薪"]),
    ("免押金名额", 0.30, ["免押金", "名额"]),
    ("客服联系方式", 0.25, ["客服", "QQ"]),
    ("花呗焦虑诱导", 0.25, ["花呗", "焦虑"]),
    ("下载APP任务", 0.35, ["下载", "APP"]),
    ("高额兼职收入", 0.35, ["兼职", "多做多得"]),
]

SUSPICIOUS_PHRASES = {
    "抖音点赞",
    "淘宝刷单",
    "文案校对",
    "智能手机",
    "不限时间",
    "不限地点",
    "一单",
    "多做多得",
    "老员工",
    "保底",
    "日薪",
    "免押金",
    "马上行动",
    "改变你的生活",
}

SUSPICIOUS_DOMAIN_PARTS = {
    "app-download",
    "download",
    "zj-app",
    "task",
    "job",
}


def detect_high_risk_rules(text: str) -> list[RuleHit]:
    hits: list[RuleHit] = []

    for name, weight, terms in HIGH_RISK_PATTERNS:
        if all(term.lower() in text.lower() for term in terms):
            hits.append(RuleHit(name=name, weight=weight, evidence=" + ".join(terms)))

    phrase_hits = [phrase for phrase in SUSPICIOUS_PHRASES if phrase.lower() in text.lower()]
    if len(phrase_hits) >= 3:
        hits.append(RuleHit("多个刷单诈骗短语", 0.35, "、".join(phrase_hits[:6])))

    if re.search(r"(客服)?QQ[:：]?\s*\d{5,}", text, flags=re.IGNORECASE):
        hits.append(RuleHit("QQ客服引流", 0.25, "QQ联系方式"))

    if re.search(r"(日薪|保底|报酬|一单).{0,8}\d+\s*[-~到至]\s*\d+\s*元", text):
        hits.append(RuleHit("明确金钱诱导", 0.30, "任务报酬区间"))

    domains = extract_domains(text)
    suspicious_domains = [
        domain for domain in domains
        if any(part in domain.lower() for part in SUSPICIOUS_DOMAIN_PARTS)
    ]
    if suspicious_domains and any(term in text for term in ["下载", "APP", "客服", "兼职", "刷单"]):
        hits.append(RuleHit("可疑APP下载域名", 0.40, "、".join(suspicious_domains[:3])))

    return hits


def high_risk_score(text: str) -> tuple[float, list[str]]:
    hits = detect_high_risk_rules(text)
    score = min(sum(hit.weight for hit in hits), 0.85)
    descriptions = [f"{hit.name}({hit.evidence})" for hit in hits]
    return score, descriptions
