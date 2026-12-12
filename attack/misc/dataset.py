"""Dataset loading utilities for the MIA framework."""

import json
import logging
import os
from random import shuffle
from typing import Dict, Any, Optional,List
from datasets import Dataset, load_dataset
from attacks.utils import batch_nlloss

import torch
from datasets import Dataset



class DatasetProcessor:
    """Handles dataset processing and NLL computation."""

    def __init__(self, model, tokenizer, device: torch.device, global_config: Dict[str, Any]):
        """Initialize the dataset processor."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.global_config = global_config

    def init_dataset(self, ds_info: Dict[str, Any], mask_id: int, shift_logits: bool,
                     test_samples: Optional[int] = None) -> Dataset:
        """Load and preprocess a dataset, calculating NLLoss based on model properties."""
        
        dataset = self._load_dataset(ds_info)
        

        if test_samples is not None and 0 < test_samples < len(dataset):
            seed = self.global_config.get("seed", 42)
            dataset = dataset.shuffle(seed=seed).select(range(test_samples))

        logging.info(f"Processing dataset for NLL: mask_id={mask_id}, shift_logits={shift_logits}")
        dataset = self._compute_nll(dataset, mask_id, shift_logits)
        return dataset

    def _load_dataset(self, ds_info: Dict[str, Any]) -> Dataset:
        """Load dataset based on configuration."""
        if "json_train_path" in ds_info and "json_test_path" in ds_info:
            return load_json_dataset(ds_info["json_train_path"], ds_info["json_test_path"])
        elif "mimir_name" in ds_info:
            return load_mimir_dataset(name=ds_info["mimir_name"], split=ds_info["split"])
        elif "name" in ds_info:
            from datasets import load_dataset
            return load_dataset(
                ds_info["name"],
                name=ds_info.get("config_name"),
                split=ds_info["split"],
                trust_remote_code=True
            )
        else:
            raise ValueError("Dataset configuration is missing required keys")

    def _compute_nll(self, dataset: Dataset, mask_id: int, shift_logits: bool) -> Dataset:
        """Compute NLL for the dataset."""

        def process_batch(batch):
            nlloss_batch_result = batch_nlloss(
                batch,
                self.model,
                self.tokenizer,
                self.device,
                shift_logits=shift_logits,
                mask_id=mask_id,
                max_length=self.global_config["max_length"]
            )
            return {**batch, **nlloss_batch_result}

        # Columns to keep
        keep_columns = ['label', 'text', 'nlloss']
        remove_columns = [col for col in dataset.column_names if col not in keep_columns]

        map_kwargs = {
            "batched": True,
            "batch_size": self.global_config["batch_size"],
            "remove_columns": remove_columns,
            "load_from_cache_file": False,
        }

        # Avoid spawning subprocess workers when <=1 to prevent pickling issues
        # with large model objects and safetensors handles.
        num_proc = self.global_config.get("dataset_map_num_proc", None)
        if isinstance(num_proc, int) and num_proc > 1:
            map_kwargs["num_proc"] = num_proc

        return dataset.map(
            process_batch,
            **map_kwargs,
        )

def get_printable_ds_name(ds_info: Dict[str, Any]) -> str:
    """Generate a printable dataset name from the dataset configuration."""
    name_to_print = "unknown_dataset"

    if "name" in ds_info:
        name_to_print = ds_info["name"]
    elif "mimir_name" in ds_info:
        name_to_print = ds_info["mimir_name"]
    elif "json_train_path" in ds_info:
        parent_dir = os.path.basename(os.path.dirname(ds_info["json_train_path"]))
        name_to_print = parent_dir if parent_dir else "custom_json"

    if "split" in ds_info and ("name" in ds_info or "mimir_name" in ds_info):
        name_to_print = f"{name_to_print}_{ds_info['split']}"

    return name_to_print.replace("/", "_").replace("\\", "_")


def load_mimir_dataset(name: str, split: str) -> Dataset:
    """Load a dataset from the MIMIR collection."""
    dataset = load_dataset("iamgroot42/mimir", name, split=split)

    if 'label' not in dataset.column_names:
        if 'member' in dataset.column_names and 'nonmember' in dataset.column_names:
            all_texts = [dataset['member'][k] for k in range(len(dataset))]
            all_labels = [1] * len(dataset)
            all_texts += [dataset['nonmember'][k] for k in range(len(dataset))]
            all_labels += [0] * len(dataset)

            new_dataset = Dataset.from_dict({"text": all_texts, "label": all_labels})
            return new_dataset
        else:
            raise ValueError("Dataset does not contain required columns")

    return dataset


def _extract_texts_from_loaded_json(data: Any) -> List[str]:
    """
    Normalize various JSON shapes into a list[str].
    Supported:
      1) {"data": {"text": [...]}}  (nested)
      2) ["text1", "text2", ...]
      3) [{"text": "..."}, {"text": "..."} , ...]
      4) {"text": "..."}  or {"text": [...]}  (single object)
      5) other -> stringified
    """
    # case 1: nested {"data":{"text":...}}
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], dict) and "text" in data["data"]:
        data = data["data"]["text"]

    # case 4: {"text": "..."} or {"text":[...]}
    if isinstance(data, dict) and "text" in data:
        data = data["text"]

    # now normalize
    texts: List[str] = []

    if isinstance(data, list):
        for item in data:
            if item is None:
                continue
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                # list of {"text": "..."}
                if "text" in item:
                    v = item["text"]
                    if v is None:
                        continue
                    if isinstance(v, str):
                        texts.append(v)
                    elif isinstance(v, list):
                        texts.append(" ".join(map(str, v)))
                    else:
                        texts.append(str(v))
                else:
                    texts.append(str(item))
            elif isinstance(item, (list, tuple)):
                texts.append(" ".join(map(str, item)))
            else:
                texts.append(str(item))
        return texts

    # single string
    if isinstance(data, str):
        return [data]

    # fallback
    return [str(data)]


def _load_texts_from_path(path: str) -> List[str]:
    """
    Load texts from either JSON (single document) or JSONL (one json per line).
    Always returns list[str].
    """
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            return _extract_texts_from_loaded_json(data)
        except json.JSONDecodeError:
            # JSONL fallback
            f.seek(0)
            texts: List[str] = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # JSONL line could be {"text": "..."} or plain string or any object
                if isinstance(obj, dict) and "text" in obj:
                    v = obj["text"]
                    if v is None:
                        continue
                    if isinstance(v, str):
                        texts.append(v)
                    elif isinstance(v, list):
                        texts.append(" ".join(map(str, v)))
                    else:
                        texts.append(str(v))
                elif isinstance(obj, str):
                    texts.append(obj)
                else:
                    texts.append(str(obj))
            return texts


def load_json_dataset(train_path: str, test_path: str) -> Dataset:
    """Load dataset from JSON/JSONL files, assigning labels accordingly. Always produces text: list[str]."""
    train_texts = _load_texts_from_path(train_path)
    test_texts  = _load_texts_from_path(test_path)

    train_labels = [1] * len(train_texts)
    test_labels  = [0] * len(test_texts)

    all_texts = train_texts + test_texts
    all_labels = train_labels + test_labels

    combined = list(zip(all_texts, all_labels))
    shuffle(combined)

    all_texts, all_labels = zip(*combined) if combined else ([], [])

    return Dataset.from_dict({"text": list(all_texts), "label": list(all_labels)})