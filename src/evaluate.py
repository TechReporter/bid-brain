"""
Phase 5: Evaluation
Runs all four approaches on the same held-out prompts:
  1. Rule-based baseline
  2. SFT model
  3. DPO model
  4. GRPO model

Produces the result table, charts, and saves results.csv.
"""

import re
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
import sys
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    HF_SFT_REPO, HF_DPO_REPO, HF_GRPO_REPO, HF_DATASET_REPO,
    EVAL_SAMPLE_SIZE, EFFICIENT_WIN_RATE_LOW, EFFICIENT_WIN_RATE_HIGH
)


# ── Rule-Based Baseline ───────────────────────────────────────────────────────

def rule_based_strategy(prompt: str) -> str:
    """
    Fixed threshold rule-based bidding.
    This is what most basic bidding systems do.
    """
    win_rate = _extract_win_rate(prompt)
    if win_rate is None:
        return "Maintain current bids. No clear signal to adjust."

    if win_rate < 0.15:
        return "Raise bids by 10%. Win rate is low."
    elif win_rate > 0.35:
        return "Reduce bids by 10%. Win rate is high."
    else:
        return "Hold current bids. Win rate is in acceptable range."


def _extract_win_rate(prompt: str) -> float | None:
    match = re.search(r"Win rate:\s*([\d.]+)%", prompt)
    return float(match.group(1)) / 100.0 if match else None


def _extract_market_price(prompt: str) -> float | None:
    match = re.search(r"market clearing price:\s*([\d.]+)", prompt)
    return float(match.group(1)) if match else None


# ── Reward Scoring (same function as GRPO) ───────────────────────────────────

def score_response(prompt: str, response: str) -> float:
    """Score a single response — identical logic to GRPO reward function."""
    reward = 0.0
    win_rate  = _extract_win_rate(prompt)
    resp_lower = response.lower()

    if win_rate is not None:
        if win_rate < EFFICIENT_WIN_RATE_LOW:
            if any(w in resp_lower for w in ["raise", "increase", "higher", "boost"]):
                reward += 2.0
            elif any(w in resp_lower for w in ["cut", "reduce", "lower", "decrease"]):
                reward -= 1.5
            else:
                reward += 0.5
        elif win_rate > EFFICIENT_WIN_RATE_HIGH:
            if any(w in resp_lower for w in ["cut", "reduce", "lower", "decrease"]):
                reward += 2.0
            elif any(w in resp_lower for w in ["raise", "increase", "higher", "boost"]):
                reward -= 1.5
            else:
                reward += 0.5
        else:
            if any(w in resp_lower for w in ["maintain", "hold", "nudge", "minor"]):
                reward += 2.0
            else:
                reward += 1.0

    reward += 0.5 if re.search(r"\d+[-–]?\d*\s*%", response) else 0.0

    words = len(response.split())
    if 30 <= words <= 180:
        reward += 0.3
    elif words < 10:
        reward -= 0.5

    return float(reward)


def win_rate_in_band(prompt: str, response: str) -> bool:
    """
    Did the response recommend keeping/moving toward the efficient win rate band?
    """
    win_rate  = _extract_win_rate(prompt)
    resp_lower = response.lower()
    if win_rate is None:
        return False
    if win_rate < EFFICIENT_WIN_RATE_LOW:
        return any(w in resp_lower for w in ["raise", "increase", "higher", "boost"])
    elif win_rate > EFFICIENT_WIN_RATE_HIGH:
        return any(w in resp_lower for w in ["cut", "reduce", "lower", "decrease"])
    else:
        return any(w in resp_lower for w in ["maintain", "hold", "nudge"])


# ── Load LLM Pipeline ─────────────────────────────────────────────────────────

def load_pipeline(model_id: str, hf_token: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb,
        device_map="auto", token=hf_token, trust_remote_code=True
    )
    return pipeline(
        "text-generation", model=model, tokenizer=tokenizer,
        max_new_tokens=200, temperature=0.1, do_sample=True,
        return_full_text=False
    )


# ── Main Evaluation ───────────────────────────────────────────────────────────

def evaluate(hf_token: str, output_dir: str = "./results"):
    Path(output_dir).mkdir(exist_ok=True)

    # ── Load held-out prompts ──────────────────────────────────────────────────
    print("[EVAL] Loading held-out prompts...")
    ds = load_dataset(HF_DATASET_REPO, split="dpo", token=hf_token)
    # Use last 20% as held-out (not used in DPO training)
    held_out_start = int(len(ds) * 0.8)
    eval_prompts = [ds[i]["prompt"] for i in range(held_out_start, min(held_out_start + EVAL_SAMPLE_SIZE, len(ds)))]
    print(f"Evaluating on {len(eval_prompts)} prompts")

    models = {
        "Rule-Based":  None,           # no model, uses rule_based_strategy()
        "SFT":         HF_SFT_REPO,
        "DPO":         HF_DPO_REPO,
        "GRPO":        HF_GRPO_REPO,
    }

    results = {name: {"scores": [], "in_band": [], "has_pct": []} for name in models}

    for model_name, model_id in models.items():
        print(f"\n[EVAL] Running {model_name}...")

        if model_id is None:
            # Rule-based — no model needed
            for prompt in eval_prompts:
                response = rule_based_strategy(prompt)
                results[model_name]["scores"].append(score_response(prompt, response))
                results[model_name]["in_band"].append(win_rate_in_band(prompt, response))
                results[model_name]["has_pct"].append(bool(re.search(r"\d+%", response)))
        else:
            pipe = load_pipeline(model_id, hf_token)
            for prompt in eval_prompts:
                # Format prompt for the model
                full_prompt = (
                    "<|im_start|>system\nYou are a real-time bidding strategy expert.\n<|im_end|>\n"
                    f"<|im_start|>user\n{prompt}\n<|im_end|>\n<|im_start|>assistant\n"
                )
                out = pipe(full_prompt)[0]["generated_text"]
                results[model_name]["scores"].append(score_response(prompt, out))
                results[model_name]["in_band"].append(win_rate_in_band(prompt, out))
                results[model_name]["has_pct"].append(bool(re.search(r"\d+%", out)))
            del pipe
            torch.cuda.empty_cache()

    # ── Build result table ────────────────────────────────────────────────────
    rows = []
    for name, data in results.items():
        rows.append({
            "Model":               name,
            "Avg Reward Score":    round(np.mean(data["scores"]), 3),
            "Win Rate Band %":     round(np.mean(data["in_band"]) * 100, 1),
            "Specific Answer %":   round(np.mean(data["has_pct"]) * 100, 1),
            "Reward vs Baseline":  None,   # filled below
        })

    df = pd.DataFrame(rows)
    baseline = df[df["Model"] == "Rule-Based"]["Avg Reward Score"].values[0]
    df["Reward vs Baseline"] = df["Avg Reward Score"].apply(
        lambda x: f"+{((x - baseline) / baseline * 100):.1f}%" if x != baseline else "—"
    )

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(df.to_string(index=False))
    df.to_csv(f"{output_dir}/results.csv", index=False)

    # ── Plot reward distributions ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, data in results.items():
        ax.hist(data["scores"], bins=30, alpha=0.5, label=name)
    ax.set_xlabel("Reward Score")
    ax.set_ylabel("Count")
    ax.set_title("Reward Score Distribution: Rule-Based vs SFT vs DPO vs GRPO")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/reward_distribution.png", dpi=150)
    plt.close()

    # ── Plot win rate band adherence ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    band_pcts = [np.mean(results[n]["in_band"]) * 100 for n in names]
    colors = ["#aaa", "#4C72B0", "#55A868", "#C44E52"]
    bars = ax.bar(names, band_pcts, color=colors)
    ax.set_ylabel("% of Prompts with Correct Band Strategy")
    ax.set_title("Win Rate Band Adherence by Model")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, band_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/win_rate_band.png", dpi=150)
    plt.close()

    print(f"\n✓ Evaluation complete. Results saved to {output_dir}/")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_token",   required=True)
    parser.add_argument("--output_dir", default="./results")
    args = parser.parse_args()
    evaluate(args.hf_token, args.output_dir)
