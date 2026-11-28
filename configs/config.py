"""
Central config — all paths, model names, hyperparameters in one place.
Change HF_USERNAME if you fork this project.
"""

# ── Identity ──────────────────────────────────────────────────────────────────
HF_USERNAME   = "tanmoydasgupta"
PROJECT_NAME  = "bid-brain"
WANDB_PROJECT = "bid-brain"

# ── HuggingFace model repo names ──────────────────────────────────────────────
MODEL_BASE = "Qwen/Qwen2.5-1.5B-Instruct"          # base model to fine-tune
HF_SFT_REPO  = f"{HF_USERNAME}/bidding-agent-sft"
HF_DPO_REPO  = f"{HF_USERNAME}/bidding-agent-dpo"
HF_GRPO_REPO = f"{HF_USERNAME}/bidding-agent-grpo"
HF_DATASET_REPO = f"{HF_USERNAME}/ipinyou-bidding-preference"

# ── iPinYou campaigns to use ──────────────────────────────────────────────────
CAMPAIGNS = ["1458", "3386"]          # largest two campaigns in dataset
WINDOW_SIZE = 500                     # auctions in sliding state window
MIN_OUTCOME_GAP = 0.05               # min efficiency diff to form a preference pair
MAX_STATE_DISTANCE = 0.3             # max cosine dist for "similar state" pairing

# ── Training hyperparameters ──────────────────────────────────────────────────
SFT_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "max_seq_length": 512,
    "save_steps": 100,
    "logging_steps": 25,
    "save_total_limit": 2,
}

DPO_CONFIG = {
    "beta": 0.1,                      # KL penalty — start here
    "num_train_epochs": 1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "max_length": 512,
    "max_prompt_length": 256,
    "save_steps": 100,
    "logging_steps": 25,
    "save_total_limit": 2,
}

GRPO_CONFIG = {
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "learning_rate": 1e-5,
    "num_generations": 8,             # K rollouts per prompt
    "max_completion_length": 256,
    "temperature": 0.8,
    "save_steps": 50,
    "logging_steps": 10,
    "save_total_limit": 2,
}

# ── LoRA config ───────────────────────────────────────────────────────────────
LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
}

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_SAMPLE_SIZE = 500               # held-out prompts for final comparison
EFFICIENT_WIN_RATE_LOW  = 0.15       # below this = underbidding
EFFICIENT_WIN_RATE_HIGH = 0.35       # above this = overbidding
