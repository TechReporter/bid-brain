"""
Phase 4: Group Relative Policy Optimization (GRPO)
Takes the DPO-aligned model and directly optimizes it
against a reward function built from bidding outcome signals.

For each prompt, generates K=8 candidate strategies,
scores all 8, updates toward above-average responses.

Expected runtime: ~90 min on P100.
"""

import re
import torch
import wandb
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model
from trl import GRPOTrainer, GRPOConfig
import sys
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    HF_DPO_REPO, HF_GRPO_REPO, HF_DATASET_REPO,
    WANDB_PROJECT, GRPO_CONFIG, LORA_CONFIG,
    EFFICIENT_WIN_RATE_LOW, EFFICIENT_WIN_RATE_HIGH
)


# ── Reward Function ───────────────────────────────────────────────────────────

def compute_reward(prompts: list[str], responses: list[str], **kwargs) -> list[float]:
    """
    Scores each generated bid strategy response on 3 dimensions:

    1. Outcome quality (2.0 weight)
       Does the recommended strategy match what the data says works?
       Extracted from campaign state in the prompt vs response content.

    2. Specificity (0.5 weight)
       Does the response give a concrete percentage adjustment?
       Vague answers like "consider adjusting" score 0.

    3. Length sanity (0.3 weight)
       Too short = non-answer. Too long = rambling.
       Penalize both extremes.
    """
    rewards = []
    for prompt, response in zip(prompts, responses):
        reward = 0.0

        # ── Extract win rate from prompt ──────────────────────────────────────
        win_rate = _extract_win_rate(prompt)

        # ── 1. Outcome quality ────────────────────────────────────────────────
        resp_lower = response.lower()
        if win_rate is not None:
            if win_rate < EFFICIENT_WIN_RATE_LOW:
                # Underbidding — correct action is to RAISE bids
                if any(w in resp_lower for w in ["raise", "increase", "higher", "boost"]):
                    reward += 2.0
                elif any(w in resp_lower for w in ["cut", "reduce", "lower", "decrease"]):
                    reward -= 1.5   # wrong direction, penalize
                else:
                    reward += 0.5   # neutral/vague

            elif win_rate > EFFICIENT_WIN_RATE_HIGH:
                # Overbidding — correct action is to CUT bids
                if any(w in resp_lower for w in ["cut", "reduce", "lower", "decrease"]):
                    reward += 2.0
                elif any(w in resp_lower for w in ["raise", "increase", "higher", "boost"]):
                    reward -= 1.5
                else:
                    reward += 0.5

            else:
                # Efficient range — maintain with minor nudge
                if any(w in resp_lower for w in ["maintain", "hold", "nudge", "minor"]):
                    reward += 2.0
                else:
                    reward += 1.0   # partial credit for not going extreme

        # ── 2. Specificity — does it give a % number? ─────────────────────────
        has_percentage = bool(re.search(r"\d+[-–]?\d*\s*%", response))
        reward += 0.5 if has_percentage else 0.0

        # ── 3. Length sanity ──────────────────────────────────────────────────
        word_count = len(response.split())
        if 30 <= word_count <= 180:
            reward += 0.3
        elif word_count < 10:
            reward -= 0.5   # too short, non-answer
        elif word_count > 300:
            reward -= 0.2   # too long, rambling

        # ── Penalize hedge phrases ────────────────────────────────────────────
        hedge_phrases = ["it depends", "hard to say", "could go either way", "uncertain"]
        for phrase in hedge_phrases:
            if phrase in resp_lower:
                reward -= 0.3

        rewards.append(float(reward))

    return rewards


def _extract_win_rate(prompt: str) -> float | None:
    """Pull win rate percentage from the prompt text."""
    match = re.search(r"Win rate:\s*([\d.]+)%", prompt)
    if match:
        return float(match.group(1)) / 100.0
    return None


# ── Data ─────────────────────────────────────────────────────────────────────

def load_grpo_prompts(hf_token: str) -> Dataset:
    """
    GRPO only needs prompts — it generates its own responses.
    Use the DPO dataset's prompts (rich campaign state descriptions).
    """
    ds = load_dataset(HF_DATASET_REPO, split="dpo", token=hf_token)

    def format_prompt(example):
        system = (
            "You are a real-time bidding strategy expert. "
            "Given a campaign's current state, recommend a specific bid adjustment "
            "with clear reasoning."
        )
        example["prompt"] = (
            f"<|im_start|>system\n{system}\n<|im_end|>\n"
            f"<|im_start|>user\n{example['prompt']}\n<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return example

    ds = ds.map(format_prompt)
    # Deduplicate prompts — GRPO only needs unique situations
    seen = set()
    unique = []
    for ex in ds:
        p = ex["prompt"][:200]  # first 200 chars as dedup key
        if p not in seen:
            seen.add(p)
            unique.append({"prompt": ex["prompt"]})

    result = Dataset.from_list(unique[:5000])   # 5k unique prompts is enough
    print(f"GRPO prompts: {len(result):,} unique situations")
    return result


# ── Model ─────────────────────────────────────────────────────────────────────

def load_dpo_model(hf_token: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(HF_DPO_REPO, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        HF_DPO_REPO,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, **LORA_CONFIG)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


# ── Train ─────────────────────────────────────────────────────────────────────

def train(hf_token: str, wandb_key: str, output_dir: str = "./checkpoints/grpo"):
    wandb.login(key=wandb_key)
    wandb.init(project=WANDB_PROJECT, name="grpo-bidding-agent")

    print("[GRPO] Loading prompts...")
    prompts_ds = load_grpo_prompts(hf_token)

    print("[GRPO] Loading DPO model...")
    model, tokenizer = load_dpo_model(hf_token)

    grpo_args = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=GRPO_CONFIG["num_train_epochs"],
        per_device_train_batch_size=GRPO_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=GRPO_CONFIG["gradient_accumulation_steps"],
        learning_rate=GRPO_CONFIG["learning_rate"],
        num_generations=GRPO_CONFIG["num_generations"],         # K rollouts per prompt
        max_completion_length=GRPO_CONFIG["max_completion_length"],
        temperature=GRPO_CONFIG["temperature"],
        save_steps=GRPO_CONFIG["save_steps"],
        save_total_limit=GRPO_CONFIG["save_total_limit"],
        logging_steps=GRPO_CONFIG["logging_steps"],
        report_to="wandb",
        bf16=True,
        push_to_hub=True,
        hub_model_id=HF_GRPO_REPO,
        hub_token=hf_token,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=compute_reward,
        args=grpo_args,
        train_dataset=prompts_ds,
        tokenizer=tokenizer,
    )

    # Key GRPO metric to watch in W&B:
    # reward/mean should trend upward over training steps
    # reward/std should stay reasonable (not collapse to 0)

    print("[GRPO] Starting training...")
    trainer.train()

    print("[GRPO] Saving and pushing to Hub...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    trainer.push_to_hub()

    wandb.finish()
    print(f"\n✓ GRPO complete. Model at: https://huggingface.co/{HF_GRPO_REPO}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_token",   required=True)
    parser.add_argument("--wandb_key",  required=True)
    parser.add_argument("--output_dir", default="./checkpoints/grpo")
    args = parser.parse_args()
    train(args.hf_token, args.wandb_key, args.output_dir)
