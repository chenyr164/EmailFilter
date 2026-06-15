from collections.abc import Iterable


SPAM_KEYWORDS = {
    "中奖",
    "大奖",
    "现金",
    "红包",
    "贷款",
    "放款",
    "低利息",
    "无抵押",
    "发票",
    "代开",
    "高收益",
    "零风险",
    "刷单",
    "兼职",
    "抖音点赞",
    "淘宝刷单",
    "日薪",
    "保底",
    "免押金",
    "客服QQ",
    "下载APP",
    "多做多得",
    "花呗",
    "返佣",
    "验证码",
    "银行卡",
    "链接",
    "身份证",
}


def keyword_score(text: str, keywords: Iterable[str] = SPAM_KEYWORDS) -> tuple[float, list[str]]:
    hits = [word for word in keywords if word in text]
    score = min(len(hits) / 3, 1.0)
    return score, hits


def predict_by_keywords(texts: Iterable[str], threshold: float = 0.34) -> list[int]:
    predictions = []
    for text in texts:
        score, _ = keyword_score(text)
        predictions.append(1 if score >= threshold else 0)
    return predictions
