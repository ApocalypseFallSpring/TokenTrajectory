# Trainer

Training scripts and configs for finetuning diffusion LMs (LLaDA / Dream / MDM) used as MIA targets.

```bash
pip install -r requirements.txt

python run.py \
  --config_path configs/lora/LLaDA-8B-Base-pretrained-pretraining-lora-1024-mimir-arxiv.yaml
```

Update dataset / base-model / `output_dir` paths in the YAML before training.  
For LLaDA reproduction, keep `transformers==4.38.2`.
