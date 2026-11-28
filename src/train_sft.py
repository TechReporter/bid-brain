"""
Phase 2: Supervised Fine-Tuning (SFT)
Teaches Qwen2.5-1.5B the language and format of bidding strategy.

Run on Kaggle (GPU P100) or Colab.
Expected runtime: ~60 min on P100 for 1.5B model.
"""

import os
import torch
import wandb
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer, SFTConfig
import sys
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    MODEL_BASE, HF_SFT_REPO, HF_DATASET_REPO,
    WANDB_PROJECT, SFT_CONFIG, LORA_CONFIG
)


def format_chat(example: dict) -> dict:
    """
    Format (prompt, response) as a chat template string.
    Qwen2.5-Instruct uses <|im_start|> / <|im_end|> tokens.
    """
    text = (
        f"<|im_start|>system\n"
        f"You are a real-time bidding strategy expert. "
        f"Given a campaign's current state, recommend a specific bid adjustment "
        f"with clear reasoning.\n<|im_end|>\n"
        f"<|im_start|>user\n{example['prompt']}\n<|im_end|>\n"
        f"<|im_start|>assistant\n{example['response']}\n<|im_end|>"
    )
    return {"text": text}


def load_sft_data(hf_token: str) -> Dataset:
    """Load SFT split from HuggingFace Hub dataset."""
    ds = load_dataset(HF_DATASET_REPO, split="sft", token=hf_token)
    ds = ds.map(format_chat)
    print(f"SFT training examples: {len(ds):,}")
    return ds


def build_model_and_tokenizer(hf_token: str):
    """Load base model in 4-bit (QLoRA) and attach LoRA adapters."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BASE, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_BASE,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        **LORA_CONFIG
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    return model, tokenizer


def train(hf_token: str, wandb_key: str, output_dir: str = "./checkpoints/sft"):
    # ── Init tracking ──────────────────────────────────────────────────────────
    wandb.login(key=wandb_key)
    wandb.init(project=WANDB_PROJECT, name="sft-qwen2.5-1.5b")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[SFT] Loading dataset...")
    train_ds = load_sft_data(hf_token)

    # 90/10 train/eval split
    split = train_ds.train_test_split(test_size=0.1, seed=42)
    train_data = split["train"]
    eval_data  = split["test"]

    # ── Model ─────────────────────────────────────────────────────────────────
    print("[SFT] Loading model...")
    model, tokenizer = build_model_and_tokenizer(hf_token)

    # ── Training args ─────────────────────────────────────────────────────────
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=SFT_CONFIG["num_train_epochs"],
        per_device_train_batch_size=SFT_CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=SFT_CONFIG["gradient_accumulation_steps"],
        learning_rate=SFT_CONFIG["learning_rate"],
        warmup_ratio=SFT_CONFIG["warmup_ratio"],
        lr_scheduler_type=SFT_CONFIG["lr_scheduler_type"],
        max_seq_length=SFT_CONFIG["max_seq_length"],
        save_steps=SFT_CONFIG["save_steps"],
        save_total_limit=SFT_CONFIG["save_total_limit"],
        logging_steps=SFT_CONFIG["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=200,
        report_to="wandb",
        fp16=False,
        bf16=True,
        dataset_text_field="text",
        push_to_hub=True,
        hub_model_id=HF_SFT_REPO,
        hub_token=hf_token,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        tokenizer=tokenizer,
    )

    print("[SFT] Starting training...")
    trainer.train()

    # ── Save & Push ───────────────────────────────────────────────────────────
    print("[SFT] Saving and pushing to Hub...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    trainer.push_to_hub()

    wandb.finish()
    print(f"\n✓ SFT complete. Model at: https://huggingface.co/{HF_SFT_REPO}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_token",   required=True)
    parser.add_argument("--wandb_key",  required=True)
    parser.add_argument("--output_dir", default="./checkpoints/sft")
    args = parser.parse_args()
    train(args.hf_token, args.wandb_key, args.output_dir)
