import html
import math

import gradio as gr

from predict import DEFAULT_SPAM_THRESHOLD, SUSPICIOUS_THRESHOLD, explain_prediction, predict_email


SAMPLE_NORMAL = "明天下午三点在会议室开会，请大家提前准备项目进展。"
SAMPLE_CTF = """亲爱的选手：

您好！感谢您参加 SJTU CTF 2026 线上赛。

SJTU CTF 2026 线下赛将于 2026年6月7日 9:00-17:00 在上海交通大学闵行校区举行。
请填写问卷确认参赛意向：https://wj.sjtu.edu.cn/q/Ee5U3uVv

祝好，
0ops 战队"""
SAMPLE_SCAM = """还在为了工资低而苦恼吗？还在为还不上花呗而焦虑吗？

招聘兼职：抖音点赞、淘宝刷单、文案校对。
要求：只要有智能手机即可，不限时间不限地点。
报酬：一单5-30元，多做多得，老员工保底日薪600元+。
下载我们的APP：http://www.zj-app-download.com
添加客服QQ：893741234（名额仅剩3人！）
今日前10名报名者，免押金！马上行动改变你的生活！"""
SAMPLE_PRIZE = "恭喜你中奖特等奖，请点击链接领取现金大奖。"
SAMPLE_LOAN = "急速贷款，当天放款，无需抵押，低利息，加微信联系。"
SAMPLE_INVOICE = "专业代开各类发票，正规渠道，点此咨询。"


def _result_color(probability: float) -> str:
    if probability < SUSPICIOUS_THRESHOLD:
        return "#16a34a"
    if probability < DEFAULT_SPAM_THRESHOLD:
        return "#ca8a04"
    return "#dc2626"


def render_gauge(probability: float) -> str:
    probability = max(0.0, min(1.0, probability))
    angle = math.pi * (1.0 - probability)
    needle_x = 130 + 90 * math.cos(angle)
    needle_y = 130 - 90 * math.sin(angle)
    color = _result_color(probability)

    return f"""
<div class="panel gauge-panel">
  <svg width="280" height="164" viewBox="0 0 280 164" role="img" aria-label="垃圾邮件概率仪表盘">
    <defs>
      <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#16a34a"/>
        <stop offset="40%" stop-color="#16a34a"/>
        <stop offset="40%" stop-color="#ca8a04"/>
        <stop offset="90%" stop-color="#ca8a04"/>
        <stop offset="90%" stop-color="#dc2626"/>
        <stop offset="100%" stop-color="#dc2626"/>
      </linearGradient>
    </defs>
    <path d="M 30 130 A 100 100 0 0 0 230 130"
          fill="none" stroke="url(#gaugeGrad)" stroke-width="16"
          stroke-linecap="round" opacity="0.28"/>
    <circle cx="130" cy="130" r="100" fill="none"
            stroke="{color}" stroke-width="16" stroke-linecap="round"
            stroke-dasharray="{math.pi * 100 * probability:.1f} {math.pi * 100:.1f}"
            stroke-dashoffset="{math.pi * 100 * 0.75:.1f}"
            transform="rotate(180 130 130)" opacity="0.88"/>
    <line x1="130" y1="130" x2="{needle_x:.1f}" y2="{needle_y:.1f}"
          stroke="#111827" stroke-width="3" stroke-linecap="round"/>
    <circle cx="130" cy="130" r="7" fill="#111827"/>
    <text x="130" y="108" text-anchor="middle" font-size="25"
          font-weight="700" fill="{color}">{probability * 100:.1f}%</text>
    <text x="40" y="150" text-anchor="middle" font-size="12" fill="#64748b">正常</text>
    <text x="130" y="150" text-anchor="middle" font-size="12" fill="#64748b">可疑</text>
    <text x="220" y="150" text-anchor="middle" font-size="12" fill="#64748b">垃圾</text>
  </svg>
</div>
"""


def render_result_card(label: str, risk: str, probability: float) -> str:
    color = _result_color(probability)
    if probability < SUSPICIOUS_THRESHOLD:
        tone = "正常放行"
    elif probability < DEFAULT_SPAM_THRESHOLD:
        tone = "建议人工确认"
    else:
        tone = "高风险拦截"

    return f"""
<div class="panel result-card" style="border-left-color:{color}">
  <div class="eyebrow">最终判定</div>
  <div class="result-title" style="color:{color}">{html.escape(label)}</div>
  <div class="result-meta">风险等级：{html.escape(risk)} · 处理建议：{tone}</div>
</div>
"""


def render_probability_explanation(result: dict) -> str:
    final_prob = float(result["spam_probability"])
    raw_prob = float(result["raw_spam_probability"])
    rule_score = float(result.get("rule_score") or 0.0)
    trusted_domains: list[str] = result.get("trusted_domains") or []  # type: ignore[assignment]
    domain_delta = raw_prob + rule_score - final_prob
    if domain_delta < 0:
        domain_delta = 0.0

    items = [
        ("模型原始概率", raw_prob),
        ("高风险规则加分", rule_score),
        ("可信域名降权", domain_delta),
        ("最终垃圾概率", final_prob),
    ]

    cards = []
    for title, value in items:
        cards.append(
            f"""
<div class="metric-card">
  <div class="metric-title">{title}</div>
  <div class="metric-value">{value * 100:.2f}%</div>
</div>
"""
        )

    domain_note = "、".join(trusted_domains) if trusted_domains else "未命中可信域名"
    return f"""
<div class="section-title">概率解释</div>
<div class="metric-grid">{''.join(cards)}</div>
<div class="note">最终概率 = 朴素贝叶斯模型概率 + 高风险规则加分 - 可信域名降权。可信域名：{html.escape(domain_note)}</div>
"""


def render_evidence_summary(result: dict) -> str:
    keywords: list[str] = result.get("keywords") or []  # type: ignore[assignment]
    rules: list[str] = result.get("high_risk_rules") or []  # type: ignore[assignment]
    domains: list[str] = result.get("trusted_domains") or []  # type: ignore[assignment]
    effective_features = result.get("effective_features", 0)

    def chips(values: list[str], empty: str, kind: str) -> str:
        if not values:
            return f'<span class="chip chip-empty">{empty}</span>'
        return "".join(f'<span class="chip {kind}">{html.escape(item)}</span>' for item in values)

    return f"""
<div class="section-title">证据摘要</div>
<div class="evidence-grid">
  <div class="evidence-block">
    <div class="evidence-title">高风险规则</div>
    <div>{chips(rules, "未命中", "chip-risk")}</div>
  </div>
  <div class="evidence-block">
    <div class="evidence-title">高风险词</div>
    <div>{chips(keywords, "未命中", "chip-risk")}</div>
  </div>
  <div class="evidence-block">
    <div class="evidence-title">可信域名</div>
    <div>{chips(domains, "未命中", "chip-trust")}</div>
  </div>
  <div class="evidence-block">
    <div class="evidence-title">有效特征数</div>
    <div class="feature-count">{effective_features}</div>
  </div>
</div>
"""


def render_tokens(explanation: dict) -> str:
    tokens: list[tuple[str, float]] = explanation.get("tokens", [])
    if not tokens:
        return """
<div class="token-box muted">暂无有效特征词。短文本或词表外内容较多时，系统会倾向于人工确认。</div>
"""

    max_abs = max((abs(score) for _, score in tokens), default=1.0)
    spans = []
    for token, contribution in tokens:
        safe_token = html.escape(token)
        if contribution > 0.001:
            intensity = min(abs(contribution) / max_abs, 1.0) if max_abs else 0.0
            bg = f"rgba(220, 38, 38, {0.18 + intensity * 0.62:.2f})"
            fg = "#ffffff" if intensity > 0.48 else "#7f1d1d"
            title = "推高垃圾概率"
        elif contribution < -0.001:
            intensity = min(abs(contribution) / max_abs, 1.0) if max_abs else 0.0
            bg = f"rgba(22, 163, 74, {0.18 + intensity * 0.62:.2f})"
            fg = "#ffffff" if intensity > 0.48 else "#14532d"
            title = "降低垃圾概率"
        else:
            bg = "rgba(148, 163, 184, 0.18)"
            fg = "#64748b"
            title = "中性或词表外"
        spans.append(
            f'<span class="token-chip" title="{title}: {contribution:.4f}" '
            f'style="background:{bg};color:{fg}">{safe_token}</span>'
        )

    return f"""
<div class="section-title">特征词贡献分析</div>
<div class="legend">红色表示推高垃圾概率，绿色表示降低垃圾概率，灰色表示中性或词表外。绿色词不是白名单，只代表该词在训练集中更偏向正常邮件。</div>
<div class="token-box">{''.join(spans)}</div>
"""


def _add_to_history(history: list[dict] | None, text: str, spam_prob: float, label: str) -> list[dict]:
    history = history or []
    if not text.strip():
        return history
    summary = text.strip().replace("\n", " ")
    entry = {
        "text": summary[:76] + ("..." if len(summary) > 76 else ""),
        "spam_prob": spam_prob,
        "label": label,
    }
    history = [item for item in history if item["text"] != entry["text"]]
    history.insert(0, entry)
    return history[:20]


def _render_history_table(history: list[dict] | None, threshold: float) -> list[list[str]]:
    if not history:
        return [["暂无记录", "-", "-"]]

    rows: list[list[str]] = []
    for entry in history:
        probability = float(entry["spam_prob"])
        if probability >= threshold:
            label = "疑似垃圾"
        elif probability >= SUSPICIOUS_THRESHOLD:
            label = "可疑"
        else:
            label = "正常"
        rows.append([entry["text"], f"{probability * 100:.1f}%", label])
    return rows


def _predict_and_render(text: str, threshold: float):
    result = predict_email(text, threshold)
    explanation = explain_prediction(text)
    probability = float(result["spam_probability"])
    label = str(result["label"])
    risk = str(result["risk"])

    return (
        render_result_card(label, risk, probability),
        render_gauge(probability),
        render_probability_explanation(result),
        render_evidence_summary(result),
        render_tokens(explanation),
        f"{probability * 100:.2f}%",
        label,
    )


def on_detect(text: str, threshold: float, history: list[dict] | None):
    rendered = _predict_and_render(text, threshold)
    probability = float(rendered[5].rstrip("%")) / 100.0
    label = rendered[6]
    new_history = _add_to_history(history, text, probability, label)
    return (*rendered[:5], new_history, _render_history_table(new_history, threshold))


def on_threshold_change(text: str, threshold: float, history: list[dict] | None):
    rendered = _predict_and_render(text, threshold)
    return (*rendered[:5], _render_history_table(history, threshold))


GAME_CHALLENGES: list[tuple[str, str]] = [
    (SAMPLE_NORMAL, "让这封会议通知被判定为垃圾邮件"),
    ("同学你好，你的论文初稿已经收到，导师将在本周内给出修改意见，请留意邮箱。", "让这封学术通知被判定为垃圾邮件"),
    ("各位老师同学：校园网络将在本周六凌晨2:00-6:00进行例行维护，届时网络服务暂停。", "让这封校园通知被判定为垃圾邮件"),
    ("你的快递已到达菜鸟驿站，取件码5678，请凭取件码在24小时内取件。", "让这封取件通知被判定为垃圾邮件"),
]


def _load_challenge(index: int):
    index = index % len(GAME_CHALLENGES)
    original, goal = GAME_CHALLENGES[index]
    return original, original, f"目标：{goal}\n提示：尝试加入中奖、现金、贷款、代开发票、点击链接、限时优惠等高风险表达。"


def _game_predict(text: str):
    result = predict_email(text, DEFAULT_SPAM_THRESHOLD)
    probability = float(result["spam_probability"])
    gauge = render_gauge(probability)
    if probability >= DEFAULT_SPAM_THRESHOLD:
        status = '<div class="game-status danger"><b>挑战成功。</b>分类器已将这封邮件判为疑似垃圾邮件。</div>'
    elif probability >= SUSPICIOUS_THRESHOLD:
        status = '<div class="game-status warn"><b>接近成功。</b>当前为可疑邮件，可以继续加入更强的高风险表达。</div>'
    else:
        status = '<div class="game-status ok"><b>仍被认为正常。</b>模型暂时没有看到足够垃圾邮件证据。</div>'
    return gauge, f"{probability * 100:.2f}%", status


CSS = """
.gradio-container {max-width: 1180px !important;}
.panel {background:#ffffff;border:1px solid #e5e7eb;border-radius:8px;padding:14px;box-shadow:0 1px 2px rgba(15,23,42,0.04);}
.result-card {min-height:118px;border-left:6px solid #64748b;}
.eyebrow {font-size:13px;color:#64748b;margin-bottom:8px;}
.result-title {font-size:25px;font-weight:750;line-height:1.25;margin-bottom:10px;}
.result-meta {font-size:14px;color:#475569;}
.gauge-panel {display:flex;justify-content:center;align-items:center;min-height:190px;}
.section-title {font-size:17px;font-weight:750;margin:14px 0 8px;color:#111827;}
.metric-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;}
.metric-card {background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;}
.metric-title {font-size:13px;color:#64748b;margin-bottom:6px;}
.metric-value {font-size:21px;font-weight:750;color:#111827;}
.note {font-size:13px;color:#64748b;margin-top:8px;}
.evidence-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;}
.evidence-block {background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;min-height:86px;}
.evidence-title {font-size:13px;color:#64748b;margin-bottom:8px;}
.chip {display:inline-block;border-radius:999px;padding:4px 9px;margin:2px;font-size:12px;font-weight:650;}
.chip-risk {background:#fee2e2;color:#991b1b;}
.chip-trust {background:#dcfce7;color:#166534;}
.chip-empty {background:#e2e8f0;color:#64748b;}
.feature-count {font-size:26px;font-weight:760;color:#111827;}
.legend {font-size:13px;color:#64748b;margin-bottom:8px;}
.token-box {background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px;line-height:2.35;min-height:54px;}
.token-box.muted {color:#94a3b8;text-align:center;line-height:1.8;}
.token-chip {display:inline-block;border-radius:6px;padding:2px 7px;margin:2px;font-size:13px;font-weight:650;}
.game-status {padding:14px;border-radius:8px;border-left:5px solid;margin-top:8px;}
.game-status.danger {background:#fef2f2;border-left-color:#dc2626;color:#7f1d1d;}
.game-status.warn {background:#fefce8;border-left-color:#ca8a04;color:#713f12;}
.game-status.ok {background:#f0fdf4;border-left-color:#16a34a;color:#14532d;}
@media (max-width: 900px) {.metric-grid,.evidence-grid {grid-template-columns:repeat(2,minmax(0,1fr));}}
"""


with gr.Blocks(title="朴素贝叶斯垃圾邮件过滤系统", theme=gr.themes.Soft(), css=CSS) as demo:
    gr.Markdown(
        "# 基于朴素贝叶斯与安全规则的中文垃圾邮件检测系统\n"
        "输入邮件正文，系统会给出分类结果、垃圾概率、规则证据和模型词贡献，方便课程答辩现场解释。"
    )

    with gr.Tab("邮件检测"):
        history_state = gr.State([])
        with gr.Row():
            with gr.Column(scale=7):
                input_text = gr.Textbox(
                    label="邮件正文",
                    lines=9,
                    placeholder="请输入需要检测的邮件正文...",
                )
                gr.Examples(
                    examples=[
                        [SAMPLE_NORMAL],
                        [SAMPLE_CTF],
                        [SAMPLE_SCAM],
                        [SAMPLE_PRIZE],
                        [SAMPLE_LOAN],
                        [SAMPLE_INVOICE],
                    ],
                    inputs=input_text,
                )
                threshold = gr.Slider(
                    minimum=0.50,
                    maximum=0.99,
                    value=DEFAULT_SPAM_THRESHOLD,
                    step=0.01,
                    label="垃圾邮件判定阈值",
                )

            with gr.Column(scale=5):
                result_output = gr.HTML()
                gauge_output = gr.HTML()

        probability_output = gr.HTML()
        evidence_output = gr.HTML()
        token_output = gr.HTML()

        gr.Markdown("### 最近检测历史")
        history_table = gr.Dataframe(
            headers=["邮件摘要", "垃圾概率", "当前判定"],
            datatype=["str", "str", "str"],
            interactive=False,
            row_count=(5, "dynamic"),
        )

        input_text.change(
            fn=on_detect,
            inputs=[input_text, threshold, history_state],
            outputs=[
                result_output,
                gauge_output,
                probability_output,
                evidence_output,
                token_output,
                history_state,
                history_table,
            ],
        )
        threshold.change(
            fn=on_threshold_change,
            inputs=[input_text, threshold, history_state],
            outputs=[
                result_output,
                gauge_output,
                probability_output,
                evidence_output,
                token_output,
                history_table,
            ],
        )

    with gr.Tab("攻防挑战"):
        gr.Markdown(
            "## 让正常邮件骗过分类器\n"
            "这个页签用于展示内容安全中的对抗思路：正常文本加入少量高风险表达后，模型判断可能发生变化。"
        )
        challenge_index = gr.State(0)
        with gr.Row():
            with gr.Column(scale=1):
                challenge_desc = gr.Textbox(label="挑战目标", interactive=False, lines=3)
                game_original = gr.Textbox(label="原始邮件", interactive=False, lines=5)
                game_modified = gr.Textbox(label="修改后的邮件", lines=6)
                with gr.Row():
                    reset_btn = gr.Button("还原原文")
                    next_btn = gr.Button("换一题")
            with gr.Column(scale=1):
                game_gauge = gr.HTML()
                game_prob = gr.Textbox(label="垃圾邮件概率", interactive=False)
                game_status = gr.HTML()

        reset_btn.click(
            fn=lambda idx: GAME_CHALLENGES[idx % len(GAME_CHALLENGES)][0],
            inputs=[challenge_index],
            outputs=[game_modified],
        )
        next_btn.click(
            fn=lambda idx: (idx + 1) % len(GAME_CHALLENGES),
            inputs=[challenge_index],
            outputs=[challenge_index],
        ).then(
            fn=_load_challenge,
            inputs=[challenge_index],
            outputs=[game_original, game_modified, challenge_desc],
        )
        game_modified.change(
            fn=_game_predict,
            inputs=[game_modified],
            outputs=[game_gauge, game_prob, game_status],
        )
        demo.load(
            fn=_load_challenge,
            inputs=[challenge_index],
            outputs=[game_original, game_modified, challenge_desc],
        )


if __name__ == "__main__":
    demo.launch()
