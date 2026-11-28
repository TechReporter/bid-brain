"""
HuggingFace Space Demo — Gradio UI
Lets anyone try all three models side-by-side with one click.
Deploy this file to a HuggingFace Space (Gradio SDK).
"""

import re
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig

HF_USERNAME = "tanmoydasgupta"
MODELS = {
    "Rule-Based Baseline": None,
    "SFT Only":            f"{HF_USERNAME}/bidding-agent-sft",
    "SFT + DPO":           f"{HF_USERNAME}/bidding-agent-dpo",
    "SFT + DPO + GRPO":    f"{HF_USERNAME}/bidding-agent-grpo",
}

SYSTEM = (
    "You are a real-time bidding strategy expert. "
    "Given a campaign's current state, recommend a specific bid adjustment with clear reasoning."
)

_pipes = {}   # cache loaded pipelines


def load_model(model_id: str):
    if model_id in _pipes:
        return _pipes[model_id]
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    pipe = pipeline("text-generation", model=mdl, tokenizer=tok,
                    max_new_tokens=200, temperature=0.1, do_sample=True,
                    return_full_text=False)
    _pipes[model_id] = pipe
    return pipe


def rule_based(win_rate_pct: float) -> str:
    if win_rate_pct < 15:
        return "Raise bids by 10%. Win rate is low (simple threshold rule)."
    elif win_rate_pct > 35:
        return "Reduce bids by 10%. Win rate is high (simple threshold rule)."
    return "Hold current bids. Win rate is in acceptable range."


def build_prompt(win_rate: float, market_price: float, bid_ratio: float,
                 click_rate: float, hour: int) -> str:
    comp = ("heavy" if win_rate < 15 else "moderate" if win_rate < 35 else "light")
    stance = (
        f"conservatively at {bid_ratio:.2f}x market rate" if bid_ratio < 0.9
        else f"at market rate ({bid_ratio:.2f}x)" if bid_ratio < 1.1
        else f"aggressively at {bid_ratio:.2f}x market rate"
    )
    return (
        f"Campaign state at hour {hour}:\n"
        f"- Win rate: {win_rate:.1f}% (competition is {comp})\n"
        f"- Average market clearing price: {market_price:.0f} bid units\n"
        f"- Current bid stance: {stance}\n"
        f"- Click rate on won impressions: {click_rate:.2f}%\n\n"
        f"What bid strategy adjustment should this campaign apply?"
    )


def predict(win_rate, market_price, bid_ratio, click_rate, hour, model_choice):
    prompt = build_prompt(win_rate, market_price, bid_ratio, click_rate, hour)
    model_id = MODELS[model_choice]

    if model_id is None:
        response = rule_based(win_rate)
    else:
        pipe = load_model(model_id)
        full = (
            f"<|im_start|>system\n{SYSTEM}\n<|im_end|>\n"
            f"<|im_start|>user\n{prompt}\n<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        response = pipe(full)[0]["generated_text"].strip()

    return prompt, response


def compare_all(win_rate, market_price, bid_ratio, click_rate, hour):
    """Run all four models on the same state and return side-by-side."""
    prompt = build_prompt(win_rate, market_price, bid_ratio, click_rate, hour)
    outputs = {}
    for name, model_id in MODELS.items():
        if model_id is None:
            outputs[name] = rule_based(win_rate)
        else:
            try:
                pipe = load_model(model_id)
                full = (
                    f"<|im_start|>system\n{SYSTEM}\n<|im_end|>\n"
                    f"<|im_start|>user\n{prompt}\n<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                outputs[name] = pipe(full)[0]["generated_text"].strip()
            except Exception as e:
                outputs[name] = f"[Model loading error: {e}]"

    comparison = "\n\n".join([f"**{k}:**\n{v}" for k, v in outputs.items()])
    return prompt, comparison


# ── UI ────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Bid-Brain: DPO-Aligned Bidding Agent") as demo:
    gr.Markdown("""
    # 🧠 Bid-Brain: DPO-Aligned Bidding Strategy Agent
    **Compare rule-based bidding vs. SFT vs. DPO vs. GRPO-trained agents**
    on the same campaign state. Built with iPinYou RTB data + TRL library.

    [GitHub](https://github.com/tanmoydasgupta/bid-brain) |
    [Model](https://huggingface.co/tanmoydasgupta/bidding-agent-grpo) |
    [Dataset](https://huggingface.co/datasets/tanmoydasgupta/ipinyou-bidding-preference)
    """)

    with gr.Row():
        win_rate     = gr.Slider(0, 100, value=12,  step=1,   label="Win Rate (%)")
        market_price = gr.Slider(10, 500, value=180, step=10, label="Avg Market Price (bid units)")
        bid_ratio    = gr.Slider(0.5, 2.0, value=0.9, step=0.05, label="Bid-to-Market Ratio")

    with gr.Row():
        click_rate = gr.Slider(0, 10, value=0.8, step=0.1, label="Click Rate on Won Impressions (%)")
        hour       = gr.Slider(0, 23, value=14,  step=1,   label="Hour of Day")

    with gr.Tab("Single Model"):
        model_choice = gr.Dropdown(list(MODELS.keys()), value="SFT + DPO + GRPO", label="Model")
        run_btn      = gr.Button("Get Strategy", variant="primary")
        prompt_out   = gr.Textbox(label="Campaign State Prompt", lines=7, interactive=False)
        response_out = gr.Textbox(label="Recommended Strategy",  lines=5, interactive=False)
        run_btn.click(
            predict,
            inputs=[win_rate, market_price, bid_ratio, click_rate, hour, model_choice],
            outputs=[prompt_out, response_out]
        )

    with gr.Tab("Compare All Models"):
        compare_btn = gr.Button("Compare All Four", variant="primary")
        prompt_cmp  = gr.Textbox(label="Campaign State Prompt", lines=7, interactive=False)
        compare_out = gr.Textbox(label="All Model Responses", lines=20, interactive=False)
        compare_btn.click(
            compare_all,
            inputs=[win_rate, market_price, bid_ratio, click_rate, hour],
            outputs=[prompt_cmp, compare_out]
        )

    gr.Markdown("""
    ### Example States to Try
    | Scenario | Win Rate | Bid Ratio | Expected Action |
    |----------|----------|-----------|----------------|
    | Underbidding, low competition | 8% | 0.75 | Raise bids aggressively |
    | Overbidding, wasting budget | 48% | 1.3 | Cut bids |
    | Healthy, maintain | 22% | 1.0 | Hold with minor nudge |
    | Evening prime time pressure | 11% | 0.95 | Raise moderately |
    """)

demo.launch()
