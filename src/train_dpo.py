"""
Phase 3: Direct Preference Optimization (DPO)
Aligns the SFT model with preference pairs:
  chosen  = strategy that led to better campaign efficiency
  rejected = strategy that led to worse efficiency

Loads SFT model from HuggingFace Hub, trains DPO, pushes result.
Expected runtime: ~45 min on P100.
"""

import torch
import wandb
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from trl import DPOTrainer, DPOConfig
import sys
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    HF_SFT_REPO, HF_DPO_REPO, HF_DATASET_REPO,
    WANDB_PROJECT, DPO_CONFIG, LORA_CONFIG
)


def load_dpo_data(hf_token: str) -> Dataset:
    """Load DPO split — (prompt, chosen, rejected) triples."""
    ds = load_dataset(HF_DATASET_REPO, split="dpo", token=hf_token)

    def add_system(example):
        system = (
            "You are a real-time bidding strategy expert. "
            "Given a campaign's current state, recommend a specific bid adjustment "
            "with clear reasoning."
        )
        example["prompt"]   = f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n{example['prompt']}\n<|im_end|>\n<|im_start|>assistant\n"
        example["chosen"]   = example["chosen"]   + "\n<|im_end|>"
        example["rejected"] = example["rejected"] + "\n<|im_end|>"
        return example

    ds = ds.map(add_system)
    # Remove helper columns DPOTrainer doesn't need
    ds = ds.remove_columns([c for c in ds.column_names if c not in ["prompt", "chosen", "rejected"]])
    print(f"DPO training pairs: {len(ds):,}")
    return ds


def load_model_for_dpo(hf_token: str):
    """
    Load the SFT checkpoint as the policy model (to be trained).
    Load same checkpoint again as frozen reference model (not updated).
    Both use 4-bit to fit on P100.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(HF_SFT_REPO, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # DPO needs left padding

    # Policy model — this gets updated
    policy_model = AutoModelForCausalLM.from_pretrained(
        HF_SFT_REPO,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,
        trust_remote_code=True,
    )
    policy_model.config.use_cache = False

    # Add fresh LoRA adapters to the policy model
    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, **LORA_CONFIG)
    policy_model = get_peft_model(policy_model, lora_cfg)
    policy_model.print_trainable_parameters()

    # Reference model — frozen copy, no LoRA, no gradient
    ref_model = AutoModelForCausalLM.from_pretrained(
        HF_SFT_REPO,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,
        trust_remote_code=True,
    )
    # Freeze all reference model parameters
    for param in ref_model.parameters():
        param.requires_grad = False

    return policy_model, ref_model, tokenizer


def train(hf_token: str, wandb_key: str, output_dir: str = "./checkpoints/dpo"):
    wandb.login(key=wandb_key)
    wandb.init(project=WANDB_PROJECT, name="dpo-bidding-agent")

    print("[DPO] Loading dataset...")
    dpo_data = load_dpo_data(hf_token)
    split = dpo_data.train_test_split(test_size=0.1, seed=42)

    print("[DPO] Loading SFT model as policy + reference...")
    policy_model, ref_model, tokenizer = load_model_for_dpo(hf_token)

    dpo_args = DPOConfig(
        output_dir=output_dir,
        beta=DPO_CONFIG["beta"],
        num_train_epochs=DPO_CONFIG["num_train_epochs"],
        per_device_train_batch_size=DPO_CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=DPO_CONFIG["gradient_accumulation_steps"],
        learning_rate=DPO_CONFIG["learning_rate"],
        warmup_ratio=DPO_CONFIG["warmup_ratio"],
        max_length=DPO_CONFIG["max_length"],
        max_prompt_length=DPO_CONFIG["max_prompt_length"],
        save_steps=DPO_CONFIG["save_steps"],
        save_total_limit=DPO_CONFIG["save_total_limit"],
        logging_steps=DPO_CONFIG["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=200,
        report_to="wandb",
        bf16=True,
        remove_unused_columns=False,
        push_to_hub=True,
        hub_model_id=HF_DPO_REPO,
        hub_token=hf_token,
    )

    trainer = DPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        args=dpo_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        tokenizer=tokenizer,
    )

    print("[DPO] Starting training...")
    trainer.train()

    # Key DPO metric to watch in W&B:
    # rewards/chosen should be > rewards/rejected throughout training
    # reward_accuracy should climb from ~50% toward 70-80%

    print("[DPO] Saving and pushing to Hub...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    trainer.push_to_hub()

    wandb.finish()
    print(f"\n✓ DPO complete. Model at: https://huggingface.co/{HF_DPO_REPO}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_token",   required=True)
    parser.add_argument("--wandb_key",  required=True)
    parser.add_argument("--output_dir", default="./checkpoints/dpo")
    args = parser.parse_args()
    train(args.hf_token, args.wandb_key, args.output_dir)
