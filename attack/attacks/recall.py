import os
import random
import numpy as np
from datasets import load_from_disk
from attacks import AbstractAttack
from attacks.utils import compute_nlloss, batch_nlloss
from datasets import Dataset, load_dataset


def make_recall_prefix(dataset, n_shots, perplexity_bucket=None):
    prefixes = []
    if perplexity_bucket is not None:
        dataset = dataset.filter(lambda x: x["perplexity_bucket"] == perplexity_bucket)

    indices = random.sample(range(len(dataset)), n_shots)
    prefixes = [dataset[i]["text"] for i in indices]

    return " ".join(prefixes)


class RecallAttack(AbstractAttack):
    def __init__(self, name, model, tokenizer, config, device):
        super().__init__(name, model, tokenizer, config, device)
        dataset_root = config['extra_non_member_dataset']
        split_name = config['split']

        # Prefer loading only the required split path to avoid reading all
        # DatasetDict splits (which may include corrupted/unneeded Arrow files).
        split_path = os.path.join(dataset_root, split_name)
        try:
            if os.path.exists(os.path.join(split_path, "state.json")):
                self.extra_non_member_dataset = load_from_disk(split_path)
            else:
                ds_dict = load_from_disk(dataset_root)  # DatasetDict fallback
                self.extra_non_member_dataset = ds_dict[split_name]
        except Exception as e:
            # Fallback to datasets hub/local dataset builder style loading.
            # This helps when local arrow shards are corrupted.
            print(f"[RecallAttack] local load_from_disk failed: {e}. Falling back to load_dataset(..., split={split_name}).")
            try:
                self.extra_non_member_dataset = load_dataset(dataset_root, split=split_name)
            except Exception as e2:
                raise RuntimeError(
                    f"Recall extra_non_member_dataset load failed for split '{split_name}'. "
                    f"Both local load_from_disk and load_dataset fallback failed. "
                    f"Please rebuild or replace the corrupted split directory: {split_path}. "
                    f"Original errors: local={e}; fallback={e2}"
                )
    def build_fixed_prefixes(self, target_dataset):
        if self.config["match_perplexity"]:
            perplexity_buckets = set(x["perplexity_bucket"] for x in target_dataset)    
            prefixes = {
                ppl: make_recall_prefix(
                    dataset=self.extra_non_member_dataset,
                    n_shots=self.config["n_shots"],
                    perplexity_bucket=ppl
                )
                for ppl in perplexity_buckets
            }
            return prefixes
        else:
            prefix = make_recall_prefix(
                dataset=self.extra_non_member_dataset,
                n_shots=self.config["n_shots"],
                perplexity_bucket=None
            )
            return [prefix]

    def build_one_prefix(self, perplexity_bucket=None):
        return make_recall_prefix(
            dataset=self.extra_non_member_dataset,
            n_shots=self.config["n_shots"],
            perplexity_bucket=perplexity_bucket
        )

    def run(self, dataset: Dataset) -> Dataset:
        # First ensure we have nlloss values
        if 'nlloss' not in dataset.column_names:
            dataset = dataset.map(
                lambda batch: batch_nlloss(batch, self.model, self.tokenizer, self.device,
                                shift_logits=self.config['model_shift_logits'],
                                mask_id=self.config['model_mask_id']),
                batched=True,
                batch_size=self.config['batch_size'],
                remove_columns=[col for col in dataset.column_names if col not in ['label', 'text', 'nlloss']],
            )

        if self.config["fixed_prefix"]:
            prefixes = self.build_fixed_prefixes(dataset)
        else:
            prefixes = None

        dataset = dataset.map(
            lambda x: self.recall_nlloss(x, prefixes=prefixes),
            batched=True,
            batch_size=self.config['batch_size'],
            new_fingerprint=f"{self.signature(dataset)}_v2",
        )
        ep = 1e-5
        dataset = dataset.map(lambda x: {self.name: x['recall_nlloss'] / (x['nlloss']+ep)})
        return dataset

    def recall_nlloss(self, batch, prefixes=None):
        if prefixes is not None:
            if self.config["match_perplexity"]:
                texts = [prefixes[ppl_bucket] + " " + text for ppl_bucket,
                         text in zip(batch["perplexity_bucket"], batch["text"])]
            else:
                texts = [prefixes[0] + " " + text for text in batch["text"]]
        else:
            if self.config["match_perplexity"]:
                texts = [self.build_one_prefix(ppl_bucket) + " " + text for ppl_bucket,
                         text in zip(batch["perplexity_bucket"], batch["text"])]
            else:
                texts = [self.build_one_prefix() + " " + text for text in batch["text"]]

        tokenized = self.tokenizer.batch_encode_plus(
                        texts,
                        return_tensors='pt',
                        padding=True,
                        truncation=True,
                        max_length=self.config.get('max_length', 512),
                    )
        token_ids = tokenized['input_ids'].to(self.device)
        attention_mask = tokenized['attention_mask'].to(self.device)
        losses = compute_nlloss(self.model, token_ids, attention_mask,
                                shift_logits=self.config['model_shift_logits'],
                                mask_id=self.config['model_mask_id'])
        return {'recall_nlloss': losses}

    def extract_features(self, batch):
        # Basic loss feature
        loss_feature = [-l for l in batch['nlloss']]
        
        # Recall feature
        texts = [self.build_one_prefix() + " " + text for text in batch["text"]]
        recall_tokenized = self.tokenizer.batch_encode_plus(
                                texts,
                                return_tensors='pt',
                                padding=True,
                                truncation=True,
                                max_length=self.config.get('max_length', 512),
                            )
        recall_losses = compute_nlloss(
            self.model, 
            recall_tokenized['input_ids'].to(self.device),
            recall_tokenized['attention_mask'].to(self.device),
            shift_logits=self.config['model_shift_logits'],
            mask_id=self.config['model_mask_id']
        )
        recall_feature = [-loss for loss in recall_losses]
        
        # Combine features
        features = np.column_stack([loss_feature, recall_feature])
        return features
