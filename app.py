import gradio as gr

from predict import DEFAULT_SPAM_THRESHOLD, predict_email


EXAMPLES = [
    ["明天下午三点在会议室开会，请大家提前准备项目进展。"],
    ["恭喜你中奖特等奖，请点击链接领取现金大奖。"],
    ["急速贷款，当天放款，无需抵押，低利息，加微信联系。"],
    ["专业代开各类发票，正规渠道，点此咨询。"],
]


def gradio_predict(text: str, threshold: float) -> tuple[str, str, str, str]:
    result = predict_email(text, threshold)
    probability = float(result["spam_probability"])
    keywords = result["keywords"] or ["未命中明显高风险词"]
    trusted_domains = result["trusted_domains"] or ["未命中可信域名"]
    details = (
        f"有效特征数: {result['effective_features']}\n"
        f"可信域名: {'、'.join(trusted_domains)}\n"
        f"原始垃圾概率: {float(result['raw_spam_probability']) * 100:.2f}%"
    )
    return (
        str(result["label"]),
        f"{probability * 100:.2f}%",
        str(result["risk"]),
        f"高风险词: {'、'.join(keywords)}\n{details}",
    )


with gr.Blocks(title="朴素贝叶斯垃圾邮件过滤系统") as demo:
    gr.Markdown("# 信息内容安全 - 朴素贝叶斯垃圾邮件过滤系统")
    gr.Markdown("输入邮件正文，系统会基于 TF-IDF 与多项式朴素贝叶斯输出分类结果、垃圾邮件概率和风险词。")

    with gr.Row():
        input_text = gr.Textbox(
            label="邮件正文",
            lines=8,
            placeholder="请输入你要检测的邮件正文...",
        )
        with gr.Column():
            threshold = gr.Slider(
                minimum=0.5,
                maximum=0.99,
                value=DEFAULT_SPAM_THRESHOLD,
                step=0.01,
                label="垃圾邮件判定阈值",
            )
            submit = gr.Button("开始检测", variant="primary")

    with gr.Row():
        label_output = gr.Textbox(label="检测结果")
        probability_output = gr.Textbox(label="垃圾邮件概率")
    with gr.Row():
        risk_output = gr.Textbox(label="风险等级")
        keyword_output = gr.Textbox(label="高风险词提示")

    gr.Examples(examples=EXAMPLES, inputs=input_text)

    submit.click(
        fn=gradio_predict,
        inputs=[input_text, threshold],
        outputs=[label_output, probability_output, risk_output, keyword_output],
    )


if __name__ == "__main__":
    demo.launch()
