import os
import yaml
import subprocess
import argparse

def run_training():
    parser = argparse.ArgumentParser(description="Batch Full Fine-tuning for LLaDA and Dream models.")
    parser.add_argument("--model_type", type=str, required=True, choices=["llada", "dream"], help="Choose model: llada or dream")
    parser.add_argument("--cuda", type=str, default="0", help="CUDA device index (e.g., 0 or 1,2,3)")
    args = parser.parse_args()

    base_data_path = os.environ.get("MIMIR_DATA_PATH", "/path/to/mimir-data")
    base_ckpt_path = os.environ.get("CHECKPOINT_PATH", "/path/to/checkpoints")

    models = {
        "llada": {
            "name": "LLaDA-8B",
            "path": os.environ.get("LLADA_BASE_PATH", "/path/to/models/LLaDA-8B-Base")
        },
        "dream": {
            "name": "Dream-7B",
            "path": os.environ.get("DREAM_BASE_PATH", "/path/to/models/Dream-7B-Base")
        }
    }

    # datasets = ["hackernews", "github",  "pile_cc","arxiv",  "pubmed_central", ]
    datasets = ["arxiv",  "pubmed_central","wikipedia_(en)"]

    selected_model = models[args.model_type]

    for ds in datasets:
        print(f"\n{'='*20} Starting Full Fine-tune: Model={args.model_type}, Dataset={ds} {'='*20}")

        run_name = f"{selected_model['name']}-Full-Finetune-{ds}"
        output_dir = f"{base_ckpt_path}/{selected_model['name']}-Full-pretraining-512-mimir-{ds}_32_5.0e-5_4epoch"

        config = {
            "run_name": run_name,
            "train_mode": "pretraining",
            "wandb_project": "Diff_LLM",
            "wandb_group": "FullFinetune",

            "dataset": {
                "train": {
                    "type": "local",
                    "path": f"{base_data_path}/train/{ds}.json"
                },
                "test": {
                    "type": "local",
                    "path": f"{base_data_path}/test/{ds}.json"
                }
            },

            "tokenizer": {
                "identifier": selected_model["path"],
                "max_length": 512
            },

            "model": {
                "identifier": selected_model["path"],
                "load_pretrained": True
            },

            # Full fine-tuning: do not include a lora section

            "training": {
                "output_dir": output_dir,
                "batch_size": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 48,
                "learning_rate": 5.0e-5,
                "weight_decay": 0.1,
                "optim": "adamw_torch",
                "num_train_epochs": 4,
                "max_steps": -1,
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
                "logging_strategy": "epoch",
                "save_total_limit": 1,
                "load_best_model_at_end": False,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
                "bf16": True,
                "fp16": False
            }
        }

        tmp_config_dir = "configs/full"
        os.makedirs(tmp_config_dir, exist_ok=True)
        tmp_config_path = os.path.join(tmp_config_dir, f"tmp_full_{args.model_type}_{ds}.yaml")

        with open(tmp_config_path, "w", encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

        cmd = [
            "python", "trainer/run.py",
            "--config_path", tmp_config_path
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.cuda

        try:
            subprocess.run(cmd, env=env, check=True)
            print(f"Task Finished: {run_name}")
        except subprocess.CalledProcessError as e:
            print(f"Task Failed: {run_name}, Error: {e}")
            continue

if __name__ == "__main__":
    run_training()
