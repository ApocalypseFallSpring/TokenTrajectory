"""
Neighbor-based MIA attack.

Loads member/non-member neighbor JSONL files aligned with the dataset order,
injects neighbor texts into the dataset, and scores each sample as
min_neighbor_loss - sample_loss.

Supported JSONL row formats:
- {"neighbors": [...]}
- {"neighbor_texts": [...]}
- ["...", "..."]
- {"text": "...", "neighbors": [...]}
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
# from datasets import Dataset
from datasets import Dataset, concatenate_datasets
from attacks import AbstractAttack


def _get_model_device(model: torch.nn.Module) -> torch.device:
    m = model.module if isinstance(model, torch.nn.DataParallel) else model
    return next(m.parameters()).device


def _get_vocab_size(model: torch.nn.Module) -> int:
    m = model.module if isinstance(model, torch.nn.DataParallel) else model
    return int(m.config.vocab_size)

def _read_jsonl_neighbors(path: str) -> List[List[str]]:
    """
    Supports JSONL line formats:
      1) [["a","b","c"]]          # your case: outer list with one inner list
      2) ["a","b","c"]            # flat list
      3) {"neighbors":[...]}      # dict
      4) {"neighbor_texts":[...]} # dict alias
    Returns:
      List[List[str]] where each outer element corresponds to one example.
    """
    neighbors_per_row: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                neighbors_per_row.append([])
                continue

            try:
                obj = json.loads(line)
            except Exception as e:
                raise ValueError(f"[neighbor.py] JSON parse error in {path}:{ln}: {e}")

            neighbors: List[str] = []

            # Case: list
            if isinstance(obj, list):
                if len(obj) == 0:
                    neighbors = []
                # Case: [["...","..."]]  -> take first inner list
                elif isinstance(obj[0], list):
                    inner = obj[0]
                    neighbors = [str(x) for x in inner if x is not None]
                # Case: ["...","..."]
                else:
                    neighbors = [str(x) for x in obj if x is not None]

            # Case: dict
            elif isinstance(obj, dict):
                if "neighbors" in obj:
                    v = obj["neighbors"]
                elif "neighbor_texts" in obj:
                    v = obj["neighbor_texts"]
                else:
                    v = None

                if isinstance(v, list):
                    # also allow dict style with [["..."]] nested
                    if len(v) > 0 and isinstance(v[0], list):
                        v = v[0]
                    neighbors = [str(x) for x in v if x is not None]
                else:
                    neighbors = []

            else:
                neighbors = []

            neighbors_per_row.append(neighbors)

    return neighbors_per_row

def _infer_label_key(dataset: Dataset) -> str:
    """
    Try common label column names.
    """
    for k in ["label", "labels", "is_member", "member", "membership"]:
        if k in dataset.column_names:
            return k
    raise KeyError(
        f"[neighbor.py] Cannot find label column. Existing columns: {dataset.column_names}. "
        f"Expected one of: label / is_member / member / membership."
    )

def _count_jsonl_lines(path: str) -> int:
    # Count non-empty lines only
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n

def attach_neighbors_by_member_split(
    dataset: Dataset,
    label_key: Optional[str],
    members_neighbor_path: str,
    nonmembers_neighbor_path: str,
    out_col: str = "neighbors",
) -> Dataset:
    """
    Attach a `neighbors` column to the dataset.

    Mapping rule:
    - Take all member examples (label==1) in their original order -> map to lines of members_neighbor_path
    - Take all non-member examples (label==0) in their original order -> map to lines of nonmembers_neighbor_path

    """
    if label_key is None:
        label_key = _infer_label_key(dataset)

    labels = list(dataset[label_key])
    member_idx = [i for i, y in enumerate(labels) if int(y) == 1]
    nonmem_idx = [i for i, y in enumerate(labels) if int(y) == 0]

    mem_neighbors = _read_jsonl_neighbors(members_neighbor_path)
    nonmem_neighbors = _read_jsonl_neighbors(nonmembers_neighbor_path)

    if len(mem_neighbors) < len(member_idx):
        raise ValueError(
            f"[neighbor.py] members neighbor file too short: "
            f"{len(mem_neighbors)} lines < {len(member_idx)} member samples"
        )
    if len(nonmem_neighbors) < len(nonmem_idx):
        raise ValueError(
            f"[neighbor.py] non-members neighbor file too short: "
            f"{len(nonmem_neighbors)} lines < {len(nonmem_idx)} non-member samples"
        )

    # Fill aligned neighbors column
    neighbors_col: List[List[str]] = [[] for _ in range(len(dataset))]

    for j, ds_i in enumerate(member_idx):
        neighbors_col[ds_i] = mem_neighbors[j]
    for j, ds_i in enumerate(nonmem_idx):
        neighbors_col[ds_i] = nonmem_neighbors[j]

    return dataset.add_column(out_col, neighbors_col)


class NeighborAttack(AbstractAttack):
    """
    Neighbor attack that scores each example using neighbor texts.

    Score definition (can change easily):
        sample_loss = NLL(text)
        neighbor_losses = [NLL(nei) for nei in neighbors]
        score = min(neighbor_losses) - sample_loss

    Intuition:
    - If the sample is from training (member), model loss on it tends to be smaller,
      so (min_neighbor_loss - sample_loss) tends to be larger.
    """

    def __init__(self, name: str, model, tokenizer, config: Dict[str, Any], device):
        super().__init__(name, model, tokenizer, config, device)
        self.device = torch.device(str(device))

        self.members_neighbor_path = self.config.get("members_neighbor_path")
        self.nonmembers_neighbor_path = (
            self.config.get("nonmembers_neighbor_path")
            or self.config.get("non_members_neighbor_path")
        )
        if not self.members_neighbor_path or not self.nonmembers_neighbor_path:
            raise ValueError(
                "neighbor attack requires members_neighbor_path and "
                "nonmembers_neighbor_path (or non_members_neighbor_path) in config"
            )

        self.label_key = self.config.get("label_key", None)  # allow override
        self.text_key = self.config.get("text_key", "text")
        self.max_length = int(self.config.get("max_length", 512))
        self.neighbors_col = self.config.get("neighbors_col", "neighbors")

    @torch.no_grad()
    def _loss_fp32(self, texts: List[str]) -> np.ndarray:
        """
        Per-example average NLL (masked by attention) in fp32, returns shape (B,).

        Uses a bool 4D attention mask so Dream (SDPA) accepts the mask; LLaDA is fine too.
        """
        if len(texts) == 0:
            return np.array([], dtype=np.float32)

        tok = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        dev = _get_model_device(self.model)
        input_ids = tok["input_ids"].to(device=dev, dtype=torch.long)
        # 2D bool mask for loss; 4D bool mask for SDPA (Dream rejects long masks)
        loss_mask_2d = tok["attention_mask"].to(device=dev, dtype=torch.bool)
        attn_mask_4d = loss_mask_2d[:, None, None, :]

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=(dev.type == "cuda"),
            ):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask_4d,
                    use_cache=False,
                    return_dict=True,
                )
                logits = outputs.logits

            vocab_size = _get_vocab_size(self.model)
            shift_logits = logits[:, :-1, :]
            shift_targets = input_ids[:, 1:]
            shift_mask = loss_mask_2d[:, :-1]
            shift_targets = shift_targets.masked_fill(~shift_mask, -100)

            per_token_loss = F.cross_entropy(
                shift_logits.reshape(-1, vocab_size).float(),
                shift_targets.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view(input_ids.size(0), -1)

            denom = shift_mask.long().sum(dim=1).clamp_min(1)
            loss = per_token_loss.sum(dim=1) / denom

        return loss.detach().cpu().numpy().astype(np.float32)
    def _score_from_losses(self, sample_loss: float, neighbor_losses: List[float]) -> float:
        if neighbor_losses is None or len(neighbor_losses) == 0:
            # no neighbors: fallback (lower confidence)
            return float(-sample_loss)

        # robust min over finite
        finite = [x for x in neighbor_losses if np.isfinite(x)]
        if len(finite) == 0:
            return float(-sample_loss)

        return float(min(finite) - sample_loss)

    def _neighbor_score_batch(self, batch: Dict[str, Any]) -> Dict[str, List[float]]:
        texts: List[str] = batch[self.text_key]
        neighbors_list: List[List[str]] = batch.get(self.neighbors_col, [[] for _ in texts])

        # 1. Compute sample losses
        sample_losses = self._loss_fp32(texts)

        # 2. Flatten all neighbors from the entire batch to process in one go
        all_neighbors_flat = []
        mapping = [] # stores number of neighbors for each sample in batch
        for nbs in neighbors_list:
            nbs_to_use = nbs[: int(self.config.get("max_neighbors_used", 25))]
            all_neighbors_flat.extend(nbs_to_use)
            mapping.append(len(nbs_to_use))

        # 3. Batch inference for all neighbors
        all_neighbor_losses = []
        if len(all_neighbors_flat) > 0:
            # Sub-batching neighbor inference to avoid OOM even with 4 GPUs
            nb_bs = int(self.config.get("neighbor_batch_size", 32))
            for i in range(0, len(all_neighbors_flat), nb_bs):
                chunk = all_neighbors_flat[i : i + nb_bs]
                all_neighbor_losses.extend(self._loss_fp32(chunk).tolist())

        # 4. Re-group and score
        scores: List[float] = []
        curr_idx = 0
        for i in range(len(texts)):
            num_nbs = mapping[i]
            sample_nb_losses = all_neighbor_losses[curr_idx : curr_idx + num_nbs]
            curr_idx += num_nbs
            
            score = self._score_from_losses(float(sample_losses[i]), sample_nb_losses)
            scores.append(score)

        # Explicitly clear intermediate huge lists
        del all_neighbors_flat, all_neighbor_losses
        torch.cuda.empty_cache()

        return {self.name: scores}

    # def run(self, dataset: Dataset) -> Dataset:
    #     # 1) attach neighbors column based on member/non-member split
    #     dataset = attach_neighbors_by_member_split(
    #         dataset=dataset,
    #         label_key=self.label_key,
    #         members_neighbor_path=self.members_neighbor_path,
    #         nonmembers_neighbor_path=self.nonmembers_neighbor_path,
    #         out_col=self.neighbors_col,
    #     )

    #     # 2) compute scores
    #     dataset = dataset.map(
    #         lambda x: self._neighbor_score_batch(x),
    #         batched=True,
    #         batch_size=int(self.config.get("batch_size", 4)),
    #         new_fingerprint=f"{self.signature(dataset)}_neighbor_v2",
    #     )
    #     return dataset


    def run(self, dataset: Dataset) -> Dataset:
        # 0) split member/non-member
        label_key = self.label_key
        if label_key is None:
            label_key = _infer_label_key(dataset)
        
        members_ds = dataset.filter(lambda x: int(x[label_key]) == 1)
        nonmembers_ds = dataset.filter(lambda x: int(x[label_key]) == 0)

        # 1) count available neighbors
        m_lines = _count_jsonl_lines(self.members_neighbor_path)
        nm_lines = _count_jsonl_lines(self.nonmembers_neighbor_path)

        # 2) choose usable size (fair: same count on both sides)
        m_use = min(len(members_ds), m_lines)
        nm_use = min(len(nonmembers_ds), nm_lines)
        use = min(m_use, nm_use)

        # 3) truncate both sides to same size
        if use < len(members_ds) or use < len(nonmembers_ds):
            print(
                f"[neighbor.py] WARN: truncating datasets due to short neighbor files. "
                f"members: {len(members_ds)} -> {use} (neighbors lines={m_lines}); "
                f"nonmembers: {len(nonmembers_ds)} -> {use} (neighbors lines={nm_lines})."
            )

        members_ds = members_ds.select(range(use))
        nonmembers_ds = nonmembers_ds.select(range(use))

        # 4) attach neighbors on truncated datasets
        truncated = concatenate_datasets([members_ds, nonmembers_ds])

        truncated = attach_neighbors_by_member_split(
            dataset=truncated,
            label_key=self.label_key,
            members_neighbor_path=self.members_neighbor_path,
            nonmembers_neighbor_path=self.nonmembers_neighbor_path,
            out_col=self.neighbors_col,
        )

        # 5) compute scores
        truncated = truncated.map(
            lambda x: self._neighbor_score_batch(x),
            batched=True,
            batch_size=int(self.config.get("batch_size", 4)),
            new_fingerprint=f"{self.signature(truncated)}_neighbor_v2",
        )
        return truncated
