import os
import yaml
import subprocess
import argparse

def run_training():
    parser = argparse.ArgumentParser(description="Batch training script for LLaDA and Dream models.")
    parser.add_argument("--model_type", type=str, required=True, choices=["llada", "dream"], help="Choose model: llada or dream")
    parser.add_argument("--cuda", type=str, default="0", help="CUDA device index (e.g., 0 or 1,2,3)")
    args = parser.parse_args()

    base_data_path = os.environ.get("MIMIR_DATA_PATH", "/path/to/mimir-data")
    base_ckpt_path = os.environ.get("CHECKPOINT_PATH", "/path/to/checkpoints")

    models = {
        "llada": {
            "name": "LLaDA-8B",
            "path": os.environ.get("LLADA_BASE_PATH", "/path/to/models/LLaDA-8B-Base"),
            "task_type": "CAUSAL_LM"
        },
        "dream": {
            "name": "Dream-7B",
            "path": os.environ.get("DREAM_BASE_PATH", "/path/to/models/Dream-7B-Base"),
            "task_type": "CAUSAL_LM"
        }
    }

    datasets = ["arxiv"]

    selected_model = models[args.model_type]

    for ds in datasets:
        print(f"\n{'='*20} Starting Task: Model={args.model_type}, Dataset={ds} {'='*20}")

        run_name = f"{selected_model['name']}-lora-pretraining-512-mimir-{ds}"
        output_dir = f"{base_ckpt_path}/{run_name}_32_5.0e-5_4epoch"

        config = {
            "run_name": run_name,
            "train_mode": "pretraining",
            "wandb_project": "Diff_LLM",
            "wandb_group": "SAMA",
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
            "lora": {
                "enabled": True,
                "r": 512,
                "lora_alpha": 1024,
                "lora_dropout": 0.05,
                "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "bias": "none",
                "task_type": selected_model["task_type"],
                "save_merged_model_at_end": True
            },
            "training": {
                "output_dir": output_dir,
                "batch_size": 1,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 32,
                "learning_rate": 1.0e-5,
                "weight_decay": 0.1,
                "warmup_steps": 500,
                "num_train_epochs": 4,
                "max_steps": -1,
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
                "logging_strategy": "epoch",
                "save_total_limit": -1,
                "bf16": True,
                "fp16": False,
                "optim": "adamw_torch",
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False
            }
        }

        tmp_config_path = f"configs/lora/tmp_{args.model_type}_{ds}.yaml"
        os.makedirs(os.path.dirname(tmp_config_path), exist_ok=True)
        with open(tmp_config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        cmd = [
            "python", "trainer/run.py",
            "--config_path", tmp_config_path
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = args.cuda

        try:
            subprocess.run(cmd, env=env, check=True)
            print(f"Successfully finished: {run_name}")
        except subprocess.CalledProcessError as e:
            print(f"Error occurred while training {run_name}: {e}")
            continue

if __name__ == "__main__":
    run_training()
