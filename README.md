# Membership Inference Attacks on Finetuned Diffusion Language Models

Code for the Token Probability Trajectory (TPT) attack and baseline membership inference methods on Diffusion Language Models (DLMs).

## Repository Structure

```
.
├── trainer/          # DLM training (LLaDA / Dream / MDM)
│   ├── model/        # Model architectures
│   ├── configs/      # Training configs (LoRA / DP / SFT)
│   ├── run.py        # Training entry
│   └── train.py
├── attack/           # Membership inference attacks
│   ├── attacks/      # TPT + baselines
│   ├── configs/      # Attack configs
│   └── run.py        # Attack entry
├── export_merged_model.py
└── requirements.txt
```

## Environment

```bash
conda create -n dlm-mia python=3.10
conda activate dlm-mia
pip install -r requirements.txt
```

Notes:
- Training LLaDA prefers `transformers==4.38.2` (see `trainer/requirements.txt`).
- Attacks need a CUDA GPU; A100 80GB is recommended for 7B/8B models.

## Data

We use the [MIMIR](https://huggingface.co/datasets/iamgroot42/mimir) benchmark.

### Option A — load MIMIR directly in attack configs

```yaml
datasets:
  - mimir_name: arxiv
    split: ngram_13_0.8
```

Available domain names include `arxiv`, `github`, `pubmed_central`, `pile_cc`, `wikipedia_(en)`, etc.  
Common splits: `ngram_7_0.2`, `ngram_13_0.2`, `ngram_13_0.8`.

### Option B — export local JSON (used by our training configs)

```python
from datasets import load_dataset
import json

name, split = "arxiv", "ngram_13_0.8"
ds = load_dataset("iamgroot42/mimir", name, split=split)

train = [{"text": t} for t in ds["member"]]
test  = [{"text": t} for t in ds["nonmember"]]

# write to e.g. mimir-data/train/arxiv.json and mimir-data/test/arxiv.json
with open("mimir-data/train/arxiv.json", "w", encoding="utf-8") as f:
    json.dump(train, f, ensure_ascii=False)
with open("mimir-data/test/arxiv.json", "w", encoding="utf-8") as f:
    json.dump(test, f, ensure_ascii=False)
```

Then point YAML paths to those files (`/path/to/mimir-data/...` placeholders).

Base pretrained models (download separately):
- [GSAI-ML/LLaDA-8B-Base](https://huggingface.co/GSAI-ML/LLaDA-8B-Base)
- [Dream-org/Dream-v0-Base-7B](https://huggingface.co/Dream-org/Dream-v0-Base-7B)

## Step 1: Train target models

Edit paths in a training YAML under `trainer/configs/`, then:

```bash
python trainer/run.py \
  --config_path trainer/configs/lora/LLaDA-8B-Base-pretrained-pretraining-lora-1024-mimir-arxiv.yaml
```

If you train with LoRA, merge adapters before attacking:

```bash
python export_merged_model.py \
  --base_model_path /path/to/LLaDA-8B-Base \
  --adapter_path /path/to/lora_checkpoint \
  --output_path /path/to/merged_model \
  --trust_remote_code
```

## Step 2: Run attacks

Edit `target_model` / dataset paths in the YAML, then:

```bash
# Main method (TPT)
python attack/run.py --config attack/configs/config_trajectory.yaml --output outputs/tpt

# Baselines (+ TPT)
python attack/run.py --config attack/configs/config_all.yaml --output outputs/all
```

TPT defaults used in the main tables: `num_steps=6`, `num_bins=2`, `aggregation=bottom_k`, `aggregation_ratio=0.05`, `seed=42`.

## Implemented Attacks

- **TPT** (`token_trajectory`): Token Probability Trajectory
- **AR-adapted**: Loss, ZLIB, Lowercase, Min-K%, Min-K%++, Bag-of-Words, ReCall, CON-ReCall, Ratio
- **Diffusion-specific**: SecMI, PIA, SAMA

Reference-based attacks (`sama`, `ratio`, `recall`, `conrecall`) need extra paths in their YAML blocks (see comments in `attack/configs/config_all.yaml` and `config_recall.yaml`).

## Hardware

- GPU: 1× NVIDIA A100 (80GB) recommended
- RAM: ≥128GB
- Disk: ≥300GB for models and datasets

## Reproducibility

All experiments use seed `42`. Monte Carlo–based methods use 16 sampling iterations unless overridden in the attack config.
