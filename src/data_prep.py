"""
Phase 1: Data Preparation
Loads iPinYou RTB data, builds campaign state vectors,
generates SFT and DPO datasets, uploads to HuggingFace Hub.

Run this on Kaggle where the iPinYou dataset is already available.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from datasets import Dataset
from huggingface_hub import HfApi
import sys
sys.path.append(str(Path(__file__).parent.parent))
from configs.config import (
    CAMPAIGNS, WINDOW_SIZE, MIN_OUTCOME_GAP,
    MAX_STATE_DISTANCE, HF_DATASET_REPO,
    EFFICIENT_WIN_RATE_LOW, EFFICIENT_WIN_RATE_HIGH
)


# ── 1. Load iPinYou Data ──────────────────────────────────────────────────────

IPINYOU_COLS = [
    "bidid", "timestamp", "logtype", "ipinyouid",
    "useragent", "IP", "region", "city", "adexchange",
    "domain", "url", "urlid", "slotid", "slotwidth",
    "slotheight", "slotvisibility", "slotformat", "slotprice",
    "creative", "bidprice", "payprice", "keypage",
    "advertiser", "usertags"
]

# Columns that exist only in winning bid logs (have payprice)
CLICK_COLS = [
    "bidid", "timestamp", "iPinyouid", "useragent", "IP",
    "region", "city", "adexchange", "domain", "url",
    "urlid", "slotid", "slotwidth", "slotheight",
    "slotvisibility", "slotformat", "slotprice",
    "creative", "bidprice", "payprice", "keypage",
    "advertiser", "usertags", "click", "conversion"
]


def load_campaign(data_dir: str, campaign_id: str) -> pd.DataFrame:
    """
    Load bid logs and click logs for one campaign, merge them.
    iPinYou stores bid logs and impression logs separately.
    Win = bidprice >= payprice (second-price auction).
    """
    data_dir = Path(data_dir)

    # Bid log — every auction the DSP participated in
    bid_path = data_dir / f"bidlog.{campaign_id}.txt"
    if not bid_path.exists():
        # Try alternate naming convention
        bid_path = data_dir / f"{campaign_id}" / "bid.log"

    bid_df = pd.read_csv(
        bid_path, sep="\t", header=None,
        names=IPINYOU_COLS, low_memory=False
    )
    bid_df["campaign_id"] = campaign_id
    bid_df["bidprice"] = pd.to_numeric(bid_df["bidprice"], errors="coerce")
    bid_df["payprice"] = pd.to_numeric(bid_df["payprice"], errors="coerce")
    bid_df["timestamp"] = pd.to_numeric(bid_df["timestamp"], errors="coerce")

    # Derive win/loss from bid vs clearing price
    bid_df["won"] = (bid_df["bidprice"] >= bid_df["payprice"]).astype(int)

    # Click log — only won impressions that received clicks
    click_path = data_dir / f"clicklog.{campaign_id}.txt"
    if click_path.exists():
        click_df = pd.read_csv(
            click_path, sep="\t", header=None,
            names=CLICK_COLS, low_memory=False
        )
        click_df["click"] = 1
        bid_df = bid_df.merge(
            click_df[["bidid", "click", "conversion"]],
            on="bidid", how="left"
        )
    else:
        bid_df["click"] = 0
        bid_df["conversion"] = 0

    bid_df["click"] = bid_df["click"].fillna(0).astype(int)
    bid_df["conversion"] = bid_df["conversion"].fillna(0).astype(int)

    return bid_df.sort_values("timestamp").reset_index(drop=True)


def load_all_campaigns(data_dir: str) -> pd.DataFrame:
    """Load and concatenate all configured campaigns."""
    dfs = []
    for cid in CAMPAIGNS:
        try:
            df = load_campaign(data_dir, cid)
            print(f"Campaign {cid}: {len(df):,} auctions loaded")
            dfs.append(df)
        except Exception as e:
            print(f"Campaign {cid} failed to load: {e}")
    return pd.concat(dfs, ignore_index=True)


# ── 2. Build Campaign State Vectors ──────────────────────────────────────────

def build_campaign_states(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each auction in a campaign, compute the running state using
    the last WINDOW_SIZE auctions as context.

    State features:
      win_rate           — fraction of last N auctions won
      spend_rate         — avg payprice paid per auction (budget burn proxy)
      click_rate         — CTR on won impressions in window
      avg_market_price   — mean clearing price in window
      bid_to_market      — avg bid / avg market price (aggressiveness)
      hour_sin/cos       — time of day encoded cyclically
      future_efficiency  — clicks per unit spend in NEXT N auctions (outcome label)
    """
    all_states = []

    for cid, camp in df.groupby("campaign_id"):
        camp = camp.reset_index(drop=True)
        n = len(camp)
        if n < WINDOW_SIZE * 2:
            print(f"Campaign {cid} too small ({n} rows), skipping")
            continue

        print(f"Building states for campaign {cid} ({n:,} auctions)...")

        for i in range(WINDOW_SIZE, n - WINDOW_SIZE):
            w = camp.iloc[i - WINDOW_SIZE: i]

            # ── Past window features (the "state") ──
            win_rate = w["won"].mean()

            won_w = w[w["won"] == 1]
            spend_rate = won_w["payprice"].mean() if len(won_w) > 0 else 0.0
            click_rate = won_w["click"].mean() if len(won_w) > 0 else 0.0

            avg_market = w["payprice"].mean()
            avg_bid    = w["bidprice"].mean()
            bid_to_market = avg_bid / (avg_market + 1e-6)

            # Cyclical hour encoding
            hour = int(str(camp.iloc[i]["timestamp"])[-6:-4]) if len(str(camp.iloc[i]["timestamp"])) >= 6 else 12
            hour = max(0, min(23, hour))
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)

            # ── Future window outcome (what we're optimizing toward) ──
            f = camp.iloc[i: i + WINDOW_SIZE]
            f_won = f[f["won"] == 1]
            future_clicks = f_won["click"].sum()
            future_spend  = f_won["payprice"].sum() / 1000.0  # normalize
            future_efficiency = future_clicks / (future_spend + 1e-6)

            all_states.append({
                "campaign_id":       cid,
                "auction_idx":       i,
                "win_rate":          win_rate,
                "spend_rate":        spend_rate,
                "click_rate":        click_rate,
                "avg_market_price":  avg_market,
                "bid_to_market":     bid_to_market,
                "hour_sin":          hour_sin,
                "hour_cos":          hour_cos,
                "hour":              hour,
                "future_efficiency": future_efficiency,
            })

    return pd.DataFrame(all_states).dropna()


# ── 3. Classify Strategy Type ─────────────────────────────────────────────────

def classify_strategy(win_rate: float, bid_to_market: float) -> str:
    """
    Map numeric state to one of four strategy buckets.
    Used to generate natural-language labels for SFT/DPO text.
    """
    if win_rate < EFFICIENT_WIN_RATE_LOW and bid_to_market < 1.0:
        return "raise_aggressive"       # underbidding AND losing too much
    elif win_rate < EFFICIENT_WIN_RATE_LOW and bid_to_market >= 1.0:
        return "raise_moderate"         # losing despite fair bids — market moved
    elif win_rate > EFFICIENT_WIN_RATE_HIGH:
        return "cut"                    # winning too much — overbidding
    else:
        return "hold"                   # efficient range — small nudge only


STRATEGY_TEXTS = {
    "raise_aggressive": (
        "Raise bids by 18-22%. Win rate is critically low (below 15%) and current "
        "bids are below market average, meaning we are losing auctions to competitors "
        "who are bidding more. The inventory quality looks acceptable based on click rate. "
        "Increase aggressiveness to recover delivery pace."
    ),
    "raise_moderate": (
        "Raise bids by 10-14%. Win rate has dropped below 15% despite bidding at market "
        "rate, which indicates floor prices have risen or a new competitor entered. "
        "Modest increase to test new clearing price without overspending."
    ),
    "cut": (
        "Reduce bids by 12-16%. Win rate is above 35%, which means we are systematically "
        "overbidding — winning auctions we could have won at a lower price. "
        "Scale back to improve cost efficiency without losing meaningful volume."
    ),
    "hold": (
        "Maintain current bids with a minor upward nudge of 4-6%. Win rate is in the "
        "efficient range (15-35%) and click rate is positive. No strong signal to change "
        "strategy — small upward nudge to protect inventory access as competition varies."
    ),
}

REJECTED_TEXTS = {
    "raise_aggressive": (
        "Hold bids flat. Market conditions are uncertain and aggressive bidding "
        "risks depleting budget before high-value evening traffic opens up."
    ),
    "raise_moderate": (
        "Cut bids by 10% to preserve budget. Conservative approach during "
        "competitive pressure to avoid overpaying."
    ),
    "cut": (
        "Maintain or increase bids. High win rate reflects strong campaign momentum "
        "and indicates the audience quality is high — do not reduce."
    ),
    "hold": (
        "Cut bids by 20% to aggressively reduce spend. Current efficiency metrics "
        "suggest the campaign is overpaying for mediocre inventory."
    ),
}


def state_to_prompt(row: pd.Series) -> str:
    """Convert a numeric state row to a natural language prompt."""
    win_pct  = row["win_rate"] * 100
    ctr_pct  = row["click_rate"] * 100
    mkt      = row["avg_market_price"]
    ratio    = row["bid_to_market"]
    hour     = int(row["hour"])

    if win_pct < 15:
        comp = "heavy — win rate has dropped below 15%"
    elif win_pct < 35:
        comp = "moderate — win rate between 15-35%, healthy range"
    else:
        comp = "light — win rate above 35%, likely overbidding"

    if ratio < 0.9:
        stance = f"conservatively at {ratio:.2f}x market rate (below market)"
    elif ratio < 1.1:
        stance = f"at market rate ({ratio:.2f}x)"
    else:
        stance = f"aggressively at {ratio:.2f}x market rate (above market)"

    return (
        f"Campaign state at hour {hour}:\n"
        f"- Win rate: {win_pct:.1f}% (competition is {comp})\n"
        f"- Average market clearing price: {mkt:.0f} bid units\n"
        f"- Current bid stance: {stance}\n"
        f"- Click rate on won impressions: {ctr_pct:.2f}%\n\n"
        f"What bid strategy adjustment should this campaign apply?"
    )


# ── 4. Build SFT Dataset ──────────────────────────────────────────────────────

def build_sft_dataset(states: pd.DataFrame) -> list[dict]:
    """
    Take top-quartile states (highest future efficiency) as expert demonstrations.
    Format as instruction-response pairs for SFT.
    """
    threshold = states["future_efficiency"].quantile(0.75)
    expert = states[states["future_efficiency"] >= threshold].copy()
    expert["strategy"] = expert.apply(
        lambda r: classify_strategy(r["win_rate"], r["bid_to_market"]), axis=1
    )

    records = []
    for _, row in expert.iterrows():
        records.append({
            "prompt": state_to_prompt(row),
            "response": STRATEGY_TEXTS[row["strategy"]],
        })

    print(f"SFT dataset: {len(records):,} expert examples")
    return records


# ── 5. Build DPO Dataset ──────────────────────────────────────────────────────

def build_dpo_dataset(states: pd.DataFrame) -> list[dict]:
    """
    Find similar-state pairs with different outcomes.
    Higher-efficiency state → chosen. Lower → rejected.
    """
    feature_cols = [
        "win_rate", "spend_rate", "click_rate",
        "avg_market_price", "bid_to_market",
        "hour_sin", "hour_cos"
    ]

    scaler = StandardScaler()
    matrix = scaler.fit_transform(states[feature_cols].values)

    nn = NearestNeighbors(n_neighbors=10, metric="euclidean", algorithm="ball_tree")
    nn.fit(matrix)
    distances, indices = nn.kneighbors(matrix)

    pairs = []
    for i, (dists, neighbors) in enumerate(zip(distances, indices)):
        for dist, j in zip(dists[1:], neighbors[1:]):
            if dist > MAX_STATE_DISTANCE:
                break
            eff_i = states.iloc[i]["future_efficiency"]
            eff_j = states.iloc[j]["future_efficiency"]
            gap   = abs(eff_i - eff_j)
            if gap < MIN_OUTCOME_GAP:
                continue

            chosen_idx  = i if eff_i > eff_j else j
            rejected_idx = j if eff_i > eff_j else i

            chosen_row   = states.iloc[chosen_idx]
            rejected_row = states.iloc[rejected_idx]

            chosen_strat   = classify_strategy(chosen_row["win_rate"],   chosen_row["bid_to_market"])
            rejected_strat = classify_strategy(rejected_row["win_rate"], rejected_row["bid_to_market"])

            pairs.append({
                "prompt":   state_to_prompt(chosen_row),   # use chosen state as the prompt
                "chosen":   STRATEGY_TEXTS[chosen_strat],
                "rejected": REJECTED_TEXTS[rejected_strat],
                "outcome_gap": gap,
            })

    # Sort by outcome gap descending — highest-contrast pairs first
    pairs.sort(key=lambda x: x["outcome_gap"], reverse=True)
    pairs = pairs[:20000]   # cap at 20k
    print(f"DPO dataset: {len(pairs):,} preference pairs")
    return pairs


# ── 6. Upload to HuggingFace Hub ──────────────────────────────────────────────

def upload_to_hub(sft_records: list, dpo_records: list, hf_token: str):
    """Push both datasets to HuggingFace Hub as a single dataset repo."""
    sft_ds = Dataset.from_list(sft_records)
    dpo_ds = Dataset.from_list(dpo_records)

    from datasets import DatasetDict
    ds = DatasetDict({"sft": sft_ds, "dpo": dpo_ds})
    ds.push_to_hub(HF_DATASET_REPO, token=hf_token)
    print(f"Datasets pushed to: https://huggingface.co/datasets/{HF_DATASET_REPO}")


# ── 7. Main ───────────────────────────────────────────────────────────────────

def main(data_dir: str, hf_token: str, output_dir: str = "data"):
    Path(output_dir).mkdir(exist_ok=True)

    print("=" * 60)
    print("PHASE 1: DATA PREPARATION")
    print("=" * 60)

    # Load
    print("\n[1/5] Loading iPinYou campaigns...")
    df = load_all_campaigns(data_dir)
    print(f"Total auctions loaded: {len(df):,}")

    # Build states
    print("\n[2/5] Building campaign state vectors...")
    states = build_campaign_states(df)
    print(f"Total states built: {len(states):,}")
    states.to_parquet(f"{output_dir}/campaign_states.parquet", index=False)

    # SFT dataset
    print("\n[3/5] Building SFT dataset...")
    sft_records = build_sft_dataset(states)
    with open(f"{output_dir}/sft_dataset.jsonl", "w") as f:
        for r in sft_records:
            f.write(json.dumps(r) + "\n")

    # DPO dataset
    print("\n[4/5] Building DPO preference pairs...")
    dpo_records = build_dpo_dataset(states)
    with open(f"{output_dir}/dpo_dataset.jsonl", "w") as f:
        for r in dpo_records:
            f.write(json.dumps(r) + "\n")

    # Upload
    print("\n[5/5] Uploading to HuggingFace Hub...")
    upload_to_hub(sft_records, dpo_records, hf_token)

    print("\n✓ Phase 1 complete.")
    print(f"  SFT examples : {len(sft_records):,}")
    print(f"  DPO pairs    : {len(dpo_records):,}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",  required=True, help="Path to iPinYou data folder")
    parser.add_argument("--hf_token",  required=True, help="HuggingFace write token")
    parser.add_argument("--output_dir", default="data")
    args = parser.parse_args()
    main(args.data_dir, args.hf_token, args.output_dir)
