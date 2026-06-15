import math

import gradio as gr

from predict import DEFAULT_SPAM_THRESHOLD, SUSPICIOUS_THRESHOLD, explain_prediction, predict_email


# ---------------------------------------------------------------------------
# Gauge – SVG semicircular probability dial
# ---------------------------------------------------------------------------

def render_gauge(prob: float) -> str:
    """Render an SVG gauge showing spam probability (0–1)."""
    angle = math.pi * (1.0 - prob)          # π (left, 0%) → 0 (right, 100%)
    needle_x = 130 + 90 * math.cos(angle)
    needle_y = 130 - 90 * math.sin(angle)   # SVG y-down, so negate sin

    if prob < 0.4:
        color = "#22c55e"
    elif prob < 0.9:
        color = "#eab308"
    else:
        color = "#ef4444"

    return f'''<svg width="280" height="160" viewBox="0 0 280 160"
     style="display:block;margin:0 auto;font-family:system-ui,sans-serif">
  <defs>
    <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%"   stop-color="#22c55e"/>
      <stop offset="44%"  stop-color="#22c55e"/>
      <stop offset="44%"  stop-color="#eab308"/>
      <stop offset="89%"  stop-color="#eab308"/>
      <stop offset="89%"  stop-color="#ef4444"/>
      <stop offset="100%" stop-color="#ef4444"/>
    </linearGradient>
  </defs>

  <!-- background arc -->
  <path d="M 30 130 A 100 100 0 0 0 230 130"
        fill="none" stroke="url(#gaugeGrad)" stroke-width="16"
        stroke-linecap="round" opacity="0.3"/>

  <!-- value arc -->
  <circle cx="130" cy="130" r="100" fill="none"
          stroke="{color}" stroke-width="16" stroke-linecap="round"
          stroke-dasharray="{math.pi * 100 * prob:.1f} {math.pi * 100:.1f}"
          stroke-dashoffset="{math.pi * 100 * 0.75:.1f}"
          transform="rotate(180 130 130)" opacity="0.85"/>

  <!-- needle -->
  <line x1="130" y1="130" x2="{needle_x:.1f}" y2="{needle_y:.1f}"
        stroke="#1f2937" stroke-width="3" stroke-linecap="round"/>
  <circle cx="130" cy="130" r="7" fill="#1f2937"/>

  <!-- percentage -->
  <text x="130" y="112" text-anchor="middle" font-size="24"
        font-weight="bold" fill="{color}">{prob * 100:.1f}%</text>

  <!-- zone labels -->
  <text x="40"  y="148" text-anchor="middle" font-size="12" fill="#6b7280">正常</text>
  <text x="130" y="148" text-anchor="middle" font-size="12" fill="#6b7280">可疑</text>
  <text x="220" y="148" text-anchor="middle" font-size="12" fill="#6b7280">垃圾</text>
</svg>'''


# ---------------------------------------------------------------------------
# Token highlighting – coloured spans by spam contribution
# ---------------------------------------------------------------------------

def render_tokens(explanation: dict) -> str:
    """Render token-level spam contributions as coloured HTML spans.

    Red   = pushes probability *up*   (spam indicator)
    Green = pushes probability *down* (ham indicator)
    Grey  = neutral / out-of-vocabulary
    """
    tokens: list[tuple[str, float]] = explanation.get("tokens", [])
    if not tokens:
        return (
            '<div style="padding:16px;background:#f9fafb;border-radius:8px;'
            'min-height:44px;color:#9ca3af;text-align:center">'
            '暂无有效特征词</div>'
        )

    max_abs = max((abs(c) for _, c in tokens), default=1.0)

    spans: list[str] = []
    for token, contrib in tokens:
        if contrib > 0.001:
            intensity = min(abs(contrib) / max_abs, 1.0) if max_abs > 0 else 0
            bg = f"rgba(239, 68, 68, {intensity:.2f})"
            fg = "#fff" if intensity > 0.45 else "#1f2937"
        elif contrib < -0.001:
            intensity = min(abs(contrib) / max_abs, 1.0) if max_abs > 0 else 0
            bg = f"rgba(34, 197, 94, {intensity:.2f})"
            fg = "#fff" if intensity > 0.45 else "#1f2937"
        else:
            bg = "rgba(156, 163, 175, 0.20)"
            fg = "#9ca3af"

        spans.append(
            f'<span style="background:{bg};color:{fg};padding:2px 7px;'
            f'margin:2px;border-radius:5px;display:inline-block;font-size:13px;'
            f'font-weight:500">{token}</span>'
        )

    return (
        '<div style="line-height:2.5;padding:12px;background:#f9fafb;'
        'border-radius:8px;min-height:44px">'
        + " ".join(spans)
        + "</div>"
    )


# ---------------------------------------------------------------------------
# History pool helpers
# ---------------------------------------------------------------------------

def _add_to_history(history: list[dict] | None, text: str, spam_prob: float) -> list[dict]:
    if history is None:
        history = []
    if not text.strip():
        return history
    entry = {
        "text": text[:80] + ("…" if len(text) > 80 else ""),
        "spam_prob": spam_prob,
    }
    # deduplicate by exact text
    for item in history:
        if item["text"] == entry["text"]:
            history.remove(item)
            break
    history.insert(0, entry)
    return history[:20]


def _render_history_table(history: list[dict] | None, threshold: float) -> list[list[str]]:
    if not history:
        return [["—", "—", "尚无记录"]]

    rows: list[list[str]] = []
    for entry in history:
        p = entry["spam_prob"]
        if p >= threshold:
            label = "🚫 垃圾"
        elif p >= SUSPICIOUS_THRESHOLD:
            label = "⚠️ 可疑"
        else:
            label = "✅ 正常"
        rows.append([entry["text"], f"{p * 100:.1f}%", label])
    return rows


# ---------------------------------------------------------------------------
# Core predict + render (stateless — no history mutation)
# ---------------------------------------------------------------------------

def _predict_and_render(text: str, threshold: float) -> tuple[str, str, str, str, str, str]:
    """Return (label, prob_str, risk, gauge_html, token_html, detail_md)."""
    result = predict_email(text, threshold)
    explanation = explain_prediction(text)

    prob = float(result["spam_probability"])
    raw_prob = float(result["raw_spam_probability"])

    gauge_html = render_gauge(prob)
    token_html = render_tokens(explanation)

    keywords: list[str] = result.get("keywords") or []  # type: ignore[assignment]
    kw_str = "、".join(keywords) if keywords else "无"

    domains: list[str] = result.get("trusted_domains") or []  # type: ignore[assignment]
    domain_str = "、".join(domains) if domains else "无"

    detail_md = (
        f"**📊 有效特征数**: {result['effective_features']}  \n"
        f"**🔗 可信域名**: {domain_str}  \n"
        f"**🎯 原始概率**: {raw_prob * 100:.2f}%"
        + (f" → 域名调整后 {prob * 100:.2f}%" if domains else "")
        + f"  \n**⚠️ 命中高风险词**: {kw_str}"
    )

    return (
        str(result["label"]),
        f"{prob * 100:.2f}%",
        str(result["risk"]),
        gauge_html,
        token_html,
        detail_md,
    )


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------

def on_text_change(text: str, threshold: float, history: list[dict] | None):
    """Text changed: predict + add to history."""
    rendered = _predict_and_render(text, threshold)
    prob = float(rendered[1].rstrip("%")) / 100.0
    new_history = _add_to_history(history, text, prob)
    hist_data = _render_history_table(new_history, threshold)
    return (*rendered, new_history, hist_data)


def on_threshold_change(text: str, threshold: float, history: list[dict] | None):
    """Threshold changed: re-predict current text (no history add) + re-render history."""
    rendered = _predict_and_render(text, threshold)
    hist_data = _render_history_table(history, threshold)
    return (*rendered, hist_data)


def on_threshold_hist_only(history: list[dict] | None, threshold: float):
    """Threshold drag → only re-render the history table labels."""
    return _render_history_table(history, threshold)


# ---------------------------------------------------------------------------
# Game helpers
# ---------------------------------------------------------------------------

GAME_CHALLENGES: list[tuple[str, str]] = [
    (
        "明天下午三点在会议室开会，请大家提前准备项目进展报告。",
        "让这封会议通知被判定为垃圾邮件",
    ),
    (
        "同学你好，你的论文初稿已经收到，导师将在本周内给出修改意见，请留意邮箱。",
        "让这封学术通知被判定为垃圾邮件",
    ),
    (
        "各位老师同学：校园网络将在本周六凌晨2:00-6:00进行例行维护，届时网络服务暂停。",
        "让这封校园通知被判定为垃圾邮件",
    ),
    (
        "你的快递已到达菜鸟驿站，取件码5678，请凭取件码在24小时内取件。",
        "让这封取件通知被判定为垃圾邮件",
    ),
    (
        "本周五下午两点在图书馆报告厅举办学术讲座，主题为人工智能前沿，欢迎参加。",
        "让这封讲座通知被判定为垃圾邮件",
    ),
]


def _load_challenge(idx: int):
    idx = idx % len(GAME_CHALLENGES)
    original, desc = GAME_CHALLENGES[idx]
    tip = (
        f"**🎯 目标**: {desc}\n\n"
        "**💡 提示**: 尝试插入「中奖」「现金」「贷款」「代开发票」「点击链接」「限时优惠」等关键词！"
    )
    return original, original, tip


def _game_predict(modified: str):
    """Run prediction for game tab, return gauge + prob_str + status HTML."""
    result = predict_email(modified, DEFAULT_SPAM_THRESHOLD)
    prob = float(result["spam_probability"])
    gauge_html = render_gauge(prob)

    if prob >= DEFAULT_SPAM_THRESHOLD:
        status = (
            '<div style="padding:14px;background:#fef2f2;border-left:4px solid #ef4444;'
            'border-radius:8px;font-size:16px;margin:8px 0">'
            "🎉 <b>恭喜！分类器被成功欺骗！</b>该邮件被判为垃圾邮件！<br>"
            "<small>你证明了：再正常的邮件，加点\"料\"也能绕过 AI。</small></div>"
        )
    elif prob >= SUSPICIOUS_THRESHOLD:
        status = (
            '<div style="padding:14px;background:#fefce8;border-left:4px solid #eab308;'
            'border-radius:8px;font-size:16px;margin:8px 0">'
            "🤔 <b>接近了！</b>当前标记为可疑邮件，再试试加强措辞…</div>"
        )
    else:
        status = (
            '<div style="padding:14px;background:#f0fdf4;border-left:4px solid #22c55e;'
            'border-radius:8px;font-size:16px;margin:8px 0">'
            "📭 <b>还差得远</b>——分类器很确信这是正常邮件，继续添加可疑词汇吧！</div>"
        )

    return gauge_html, f"{prob * 100:.2f}%", status


# ===================================================================
# Gradio UI
# ===================================================================

with gr.Blocks(title="朴素贝叶斯垃圾邮件过滤系统", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        "# 🛡️ 信息内容安全 — 朴素贝叶斯垃圾邮件过滤系统\n"
        "TF-IDF + 多项式朴素贝叶斯  ·  实时交互演示"
    )

    # ---- Tab 1: 邮件检测 ----
    with gr.Tab("📧 邮件检测"):

        with gr.Row():
            with gr.Column(scale=3):
                input_text = gr.Textbox(
                    label="📝 邮件正文",
                    lines=6,
                    placeholder="请输入你要检测的邮件正文…",
                )
                gr.Examples(
                    examples=[
                        ["明天下午三点在会议室开会，请大家提前准备项目进展。"],
                        ["恭喜你中奖特等奖，请点击链接领取现金大奖。"],
                        ["急速贷款，当天放款，无需抵押，低利息，加微信联系。"],
                        ["专业代开各类发票，正规渠道，点此咨询。"],
                    ],
                    inputs=input_text,
                )

            with gr.Column(scale=2):
                threshold = gr.Slider(
                    minimum=0.50,
                    maximum=0.99,
                    value=DEFAULT_SPAM_THRESHOLD,
                    step=0.01,
                    label="🚦 垃圾邮件判定阈值",
                )
                with gr.Group():
                    label_output = gr.Textbox(label="🏷 检测结果", interactive=False)
                    prob_output = gr.Textbox(label="📈 垃圾邮件概率", interactive=False)
                    risk_output = gr.Textbox(label="⚠️ 风险等级", interactive=False)

        with gr.Row():
            with gr.Column(scale=1):
                gauge_output = gr.HTML(label="🎛 概率仪表盘")

        gr.Markdown("### 🔬 特征词贡献分析")
        gr.Markdown(
            "<small>🔴 红色 = 推高垃圾概率 · 🟢 绿色 = 降低垃圾概率 · ⚪ 灰色 = 中性/词表外</small>"
        )
        token_output = gr.HTML()

        detail_output = gr.Markdown()

        gr.Markdown("---")
        gr.Markdown("### 📋 检测历史（拖动阈值实时重判）")

        history_state = gr.State([])

        history_table = gr.Dataframe(
            headers=["邮件摘要", "垃圾概率", "当前判定"],
            datatype=["str", "str", "str"],
            interactive=False,
            label="最近 20 条记录",
            row_count=(5, "dynamic"),
        )

        # -- events --
        input_text.change(
            fn=on_text_change,
            inputs=[input_text, threshold, history_state],
            outputs=[
                label_output, prob_output, risk_output,
                gauge_output, token_output, detail_output,
                history_state, history_table,
            ],
        )

        threshold.change(
            fn=on_threshold_change,
            inputs=[input_text, threshold, history_state],
            outputs=[
                label_output, prob_output, risk_output,
                gauge_output, token_output, detail_output,
                history_table,
            ],
        )

    # ---- Tab 2: 攻防挑战 ----
    with gr.Tab("🎮 攻防挑战"):
        gr.Markdown("## 🎯 你能骗过 AI 吗？")
        gr.Markdown(
            "下面是一封 **正常邮件**，试着修改它，让分类器判定为 **垃圾邮件**！\n\n"
            "改动越少越说明你了解 AI 的弱点——这正是安全攻防的核心思想。"
        )

        challenge_idx_state = gr.State(0)

        with gr.Row():
            with gr.Column(scale=1):
                challenge_desc = gr.Markdown()
                game_original = gr.Textbox(
                    label="📝 原始邮件（不可修改）",
                    interactive=False,
                    lines=4,
                )
                game_modified = gr.Textbox(
                    label="✏️ 你的修改（在这里编辑）",
                    lines=5,
                    placeholder="在这里修改邮件内容，加入\"诱惑性\"关键词…",
                )
                with gr.Row():
                    game_reset_btn = gr.Button("🔄 还原原文", size="sm")
                    game_next_btn = gr.Button("⏭ 换一题", size="sm", variant="secondary")

            with gr.Column(scale=1):
                game_gauge = gr.HTML(label="🎛 实时垃圾概率")
                game_prob = gr.Textbox(label="📈 垃圾邮件概率", interactive=False)
                game_status = gr.HTML()

        # -- game events --
        game_reset_btn.click(
            fn=lambda idx: GAME_CHALLENGES[idx % len(GAME_CHALLENGES)][0],
            inputs=[challenge_idx_state],
            outputs=[game_modified],
        )

        game_next_btn.click(
            fn=lambda idx: (idx + 1) % len(GAME_CHALLENGES),
            inputs=[challenge_idx_state],
            outputs=[challenge_idx_state],
        ).then(
            fn=_load_challenge,
            inputs=[challenge_idx_state],
            outputs=[game_original, game_modified, challenge_desc],
        )

        game_modified.change(
            fn=_game_predict,
            inputs=[game_modified],
            outputs=[game_gauge, game_prob, game_status],
        )

        # init first challenge on load
        demo.load(
            fn=_load_challenge,
            inputs=[challenge_idx_state],
            outputs=[game_original, game_modified, challenge_desc],
        )


if __name__ == "__main__":
    demo.launch()
