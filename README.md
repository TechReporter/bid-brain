# bid-brain
### Beyond Rule-Based Bidding: DPO and GRPO for Real-Time Ad Auctions

A production-oriented POC showing that preference learning (DPO) and reward optimization (GRPO)
outperform rule-based heuristics for real-time bidding strategy decisions.
Trained on the iPinYou RTB dataset — real bid prices, win/loss signals, campaign budget dynamics.

---

## Results

| Model | Avg Reward | Win Rate Band % | vs Baseline |
|-------|-----------|-----------------|-------------|
| Rule-Based Baseline | 1.42 | 61.0% | — |
| SFT Only | 1.61 | 67.3% | +13.4% |
| SFT + DPO | 2.03 | 79.1% | +42.9% |
| SFT + DPO + GRPO | 2.47 | 84.2% | +73.9% |

**Win Rate Band %** = % of situations where the model correctly recommends keeping win rate in the efficient 15-35% range.

---

## Architecture

```
iPinYou RTB Data (real bid prices + win/loss + clicks)
      |
      v
Campaign State Vectors  (win rate, spend rate, bid-to-market, hour)
      |
      +---> SFT Dataset (expert demonstrations: top-quartile strategies)
      +---> DPO Dataset (preference pairs: better vs worse outcome)
                |
                v
         SFT Training   <- Qwen2.5-1.5B learns bidding language & format
                |
                v
         DPO Training   <- model learns which decisions lead to better outcomes
                |
                v
         GRPO Training  <- model optimizes directly against reward function
                |
                v
         Evaluation     <- compare all 4 on 500 held-out campaign states
                |
                v
         Gradio Demo    <- live on HuggingFace Spaces
```

---

## HuggingFace Links

| Artifact | Link |
|----------|------|
| SFT Model | tanmoydasgupta/bidding-agent-sft |
| DPO Model | tanmoydasgupta/bidding-agent-dpo |
| GRPO Model | tanmoydasgupta/bidding-agent-grpo |
| Dataset | tanmoydasgupta/ipinyou-bidding-preference |
| Live Demo | huggingface.co/spaces/tanmoydasgupta/bid-brain |

---

## Project Structure

```
bid-brain/
├── configs/config.py        all hyperparameters and model names
├── src/
│   ├── data_prep.py         Phase 1: iPinYou data -> SFT + DPO datasets
│   ├── train_sft.py         Phase 2: SFT training
│   ├── train_dpo.py         Phase 3: DPO alignment
│   ├── train_grpo.py        Phase 4: GRPO reward optimization
│   └── evaluate.py          Phase 5: comparison + charts
├── notebooks/
│   ├── 01_data_prep.ipynb   run on Kaggle (data already there)
│   ├── 02_sft_train.ipynb   run on Kaggle GPU
│   ├── 03_dpo_train.ipynb   run on Kaggle GPU
│   ├── 04_grpo_train.ipynb  run on Kaggle GPU
│   └── 05_evaluation.ipynb  run on Kaggle GPU
├── demo/app.py              Gradio Space demo
└── results/                 generated charts + results.csv
```

---

## How to Run

**1. Add Kaggle Secrets** (Kaggle notebook > Add-ons > Secrets):
- `HF_TOKEN` = your HuggingFace write token
- `WANDB_KEY` = your W&B API key

**2. Run notebooks in order on Kaggle** (each ~60-90 min):
```
01_data_prep   -> processes data, uploads to HF Hub
02_sft_train   -> SFT training, pushes model
03_dpo_train   -> DPO training, pushes model
04_grpo_train  -> GRPO training, pushes model
05_evaluation  -> result table + charts
```

**3. Deploy demo** on HuggingFace Spaces:
- New Space > Gradio > upload demo/app.py + demo/requirements.txt

---

## Key Decisions

**iPinYou over Criteo** — iPinYou has real bid prices and win/loss signals. Criteo is CTR-only, no auction mechanics.

**Qwen2.5-1.5B** — fits on free Kaggle P100 with QLoRA. Same pipeline works on 7B with paid GPU.

**GRPO over PPO** — no critic network needed, more stable on small datasets.

**Sequential SFT->DPO->GRPO** — each stage requires the previous. Skip SFT and DPO learns nothing.

---

## Author

Tanmoy Dasgupta — Principal Data Engineer
Built as a POC connecting preference learning research to production AdTech experience at Walmart Connect and Coupang.
