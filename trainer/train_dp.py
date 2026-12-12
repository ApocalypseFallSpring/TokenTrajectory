"""
DP-LoRA Fine-tuning for LLaDA-8B (Masked Diffusion Language Model)
v3: multi-GPU DDP + Opacus

Architecture:
  - Opacus DPDDP (DifferentiallyPrivateDistributedDataParallel) instead of standard DDP
  - Each GPU holds a full model replica (no model parallelism)
  - DistributedSampler shards data; BatchMemoryManager controls per-GPU memory
  - Only rank 0 performs logging/saving

Launch:
  torchrun --nproc_per_node=2 train_dp.py --config your_config.yaml
"""

import os
import gc
import json
import math
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus.validators import ModuleValidator
try:
    from opacus.distributed import DifferentiallyPrivateDistributedDataParallel as DPDDP
except ImportError:
    # Older Opacus versions
    DPDDP = None

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# =============================================================================
# Distributed helpers
# =============================================================================
def setup_distributed():
    """Initialize distributed process group. Env vars are set by torchrun."""
    import datetime
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(minutes=30),  # raise timeout to avoid false alarms during eval
    )
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def log_info(msg):
    """Log only on rank 0."""
    if is_main_process():
        logger.info(msg)


def log_all(msg):
    """Log on all ranks (with rank prefix)."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    logger.info(f"[Rank {rank}] {msg}")


# =============================================================================
# Config
# =============================================================================
def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# Dataset
# =============================================================================
class TextDataset(Dataset):
    def __init__(self, file_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        try:
            data = json.loads(content)
            if isinstance(data, list):
                self.examples = [item["text"] for item in data]
            else:
                raise ValueError
        except (json.JSONDecodeError, ValueError):
            for line in content.split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    self.examples.append(json.loads(line)["text"])
                except (json.JSONDecodeError, KeyError):
                    continue

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text = self.examples[idx]
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


# =============================================================================
# LLaDA Masked Diffusion Loss
# =============================================================================
MASK_TOKEN_ID = 126336


def get_mask_token_id(tokenizer) -> int:
    if hasattr(tokenizer, "mask_token_id") and tokenizer.mask_token_id is not None:
        return tokenizer.mask_token_id
    try:
        mid = tokenizer.convert_tokens_to_ids("[MASK]")
        if mid != tokenizer.unk_token_id:
            return mid
    except Exception:
        pass
    return MASK_TOKEN_ID


def forward_process(input_ids, mask_token_id, t, attention_mask=None):
    """Mask tokens with probability t; ensure each sample has at least one masked token."""
    batch_size, seq_len = input_ids.shape
    rand = torch.rand_like(input_ids.float())
    mask_indices = rand < t

    for i in range(batch_size):
        if not mask_indices[i].any():
            if attention_mask is not None:
                valid = attention_mask[i].bool().nonzero(as_tuple=True)[0]
            else:
                valid = torch.arange(seq_len, device=input_ids.device)
            if len(valid) > 0:
                mask_indices[i, valid[torch.randint(len(valid), (1,))]] = True

    noisy_ids = input_ids.clone()
    noisy_ids[mask_indices] = mask_token_id
    return noisy_ids, mask_indices


def compute_masked_diffusion_loss(model, input_ids, attention_mask, mask_token_id, eps=1e-3):
    """
    LLaDA masked diffusion loss (Opacus-compatible).
    Loss always connects to model output so Opacus hooks fire.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    effective_eps = max(eps, 2.0 / seq_len)
    t = torch.rand(batch_size, 1, device=device) * (1.0 - effective_eps) + effective_eps

    noisy_ids, mask_indices = forward_process(input_ids, mask_token_id, t, attention_mask)

    outputs = model(input_ids=noisy_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

    valid_mask = mask_indices & attention_mask.bool()

    if valid_mask.sum() == 0:
        return (logits * 0.0).sum()

    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = input_ids.view(-1)
    ce_loss = F.cross_entropy(logits_flat, targets_flat, reduction="none").view(batch_size, seq_len)
    ce_loss = ce_loss * valid_mask.float()

    masked_counts = valid_mask.float().sum(dim=1).clamp(min=1)
    per_sample_loss = ce_loss.sum(dim=1) / masked_counts / t.squeeze(1)

    return per_sample_loss.mean()


# =============================================================================
# Model Setup
# =============================================================================
def setup_model_and_tokenizer(config):
    model_id = config["model"]["identifier"]
    tokenizer_id = config["tokenizer"]["identifier"]

    log_info(f"Loading tokenizer from {tokenizer_id}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log_info(f"Loading model from {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float32,
    )

    # Disable gradient checkpointing under DP (incompatible with Opacus)
    dp_enabled = config.get("privacy", {}).get("enabled", False)
    if not dp_enabled:
        try:
            model.gradient_checkpointing_enable()
            log_info("Gradient checkpointing ENABLED (non-DP mode)")
        except (ValueError, AttributeError):
            pass

    # LoRA
    lora_cfg = config["lora"]
    if lora_cfg.get("enabled", False):
        log_info("Applying LoRA...")
        lora_dropout = lora_cfg.get("lora_dropout", 0.0)
        if lora_dropout > 0 and dp_enabled:
            log_info("Forcing lora_dropout=0 for Opacus compatibility")
            lora_dropout = 0.0

        peft_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["lora_alpha"],
            lora_dropout=lora_dropout,
            target_modules=lora_cfg["target_modules"],
            bias=lora_cfg["bias"],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, peft_config)
        if is_main_process():
            model.print_trainable_parameters()

    # Freeze base; train LoRA only
    trainable_count = 0
    frozen_count = 0
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()
    log_info(f"Parameters: {trainable_count:,} trainable, {frozen_count:,} frozen")

    return model, tokenizer


def prepare_model_for_opacus(model):
    errors = ModuleValidator.validate(model, strict=False)
    if errors:
        log_info(f"Opacus: {len(errors)} issues, attempting fix...")
        model = ModuleValidator.fix(model)
        errors = ModuleValidator.validate(model, strict=False)
        if errors:
            log_info(f"Still {len(errors)} issues after fix.")
    else:
        log_info("Model is Opacus-compatible.")
    return model


# =============================================================================
# Unwrap model helpers
# =============================================================================
def unwrap_model(model):
    """Unwrap Opacus / DPDDP / GradSampleModule layers to the underlying model."""
    m = model
    # Opacus GradSampleModule
    if hasattr(m, "_module"):
        m = m._module
    # DPDDP -> module
    if hasattr(m, "module"):
        m = m.module
    # Check one more layer (Opacus may wrap twice)
    if hasattr(m, "_module"):
        m = m._module
    return m


# =============================================================================
# Training
# =============================================================================
def train(config, local_rank):
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0

    log_all(f"Using device: cuda:{local_rank}, world_size={world_size}")

    output_dir = Path(config["training"]["output_dir"])
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Model & Tokenizer
    # -------------------------------------------------------------------------
    model, tokenizer = setup_model_and_tokenizer(config)
    mask_token_id = get_mask_token_id(tokenizer)
    log_info(f"mask_token_id = {mask_token_id}")

    # -------------------------------------------------------------------------
    # Dataset & DataLoader
    # -------------------------------------------------------------------------
    max_length = config["tokenizer"].get("max_length", 512)
    train_dataset = TextDataset(config["dataset"]["train"]["path"], tokenizer, max_length)
    log_info(f"Train dataset: {len(train_dataset)} examples")

    test_path = config["dataset"].get("test", {}).get("path")
    val_dataset = TextDataset(test_path, tokenizer, max_length) if test_path else None

    train_cfg = config["training"]
    privacy_cfg = config.get("privacy", {})
    dp_enabled = privacy_cfg.get("enabled", False)
    num_epochs = int(train_cfg.get("num_train_epochs", 10))

    # =========================================================================
    # [DDP] Logical batch sizing:
    #   config batch_size is the global logical batch size
    #   each GPU gets batch_size_per_gpu = batch_size / world_size
    #   physical_batch_size is samples per forward pass (controls per-GPU memory)
    # =========================================================================
    global_batch_size = train_cfg.get("batch_size", 4)
    physical_batch_size = train_cfg.get("dp_max_physical_batch_size", 1)
    batch_size_per_gpu = max(1, global_batch_size // world_size)

    log_info(
        f"Batch: global={global_batch_size}, per_gpu={batch_size_per_gpu}, "
        f"physical={physical_batch_size}"
    )

    # DistributedSampler ensures each GPU sees different data
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_per_gpu,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )

    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset, batch_size=1, shuffle=False, num_workers=0,
        )

    # -------------------------------------------------------------------------
    # Opacus + DDP setup
    # -------------------------------------------------------------------------
    model = prepare_model_for_opacus(model)
    model.to(device)

    log_all(
        f"GPU {local_rank} memory after model load: "
        f"{torch.cuda.memory_allocated(device) / 1e9:.2f} GB"
    )

    # =========================================================================
    # [IMPORTANT] Correct Opacus + DDP flow:
    #   1. Wrap model with DPDDP
    #   2. Create optimizer
    #   3. make_private(..., poisson_sampling=False)
    #      Poisson sampling MUST be off; otherwise Opacus replaces the DataLoader,
    #      GPUs sample independently with unequal batch counts -> NCCL deadlock.
    #      poisson_sampling=False keeps our DistributedSampler.
    # =========================================================================
    if dp_enabled:
        if DPDDP is not None:
            model = DPDDP(model)
            log_info("Wrapped model with DPDDP (Opacus distributed)")
        else:
            log_info("DPDDP not available, using standard DDP with Opacus")
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], output_device=local_rank,
            )
    else:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank,
        )
        log_info("Wrapped model with standard DDP")

    # Optimizer — create after DDP wrap
    lr = float(train_cfg.get("learning_rate", 1e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    # Privacy engine
    privacy_engine = None
    target_delta = float(privacy_cfg.get("target_delta", 1e-5))

    if dp_enabled:
        log_info("Setting up Opacus PrivacyEngine...")
        target_epsilon = float(privacy_cfg.get("target_epsilon", 1.0))
        max_grad_norm = float(privacy_cfg.get("max_grad_norm", 1.0))

        # Manually compute noise_multiplier (not using make_private_with_epsilon)
        sample_rate = batch_size_per_gpu / len(train_dataset)
        try:
            from opacus.accountants.utils import get_noise_multiplier
            noise_multiplier = get_noise_multiplier(
                target_epsilon=target_epsilon,
                target_delta=target_delta,
                sample_rate=sample_rate,
                epochs=num_epochs,
            )
            log_info(
                f"Computed noise_multiplier={noise_multiplier:.4f} for "
                f"ε={target_epsilon}, δ={target_delta}, "
                f"sample_rate={sample_rate:.6f}, epochs={num_epochs}"
            )
        except Exception as e:
            noise_multiplier = float(privacy_cfg.get("noise_multiplier", 1.0))
            log_info(f"Could not auto-compute noise: {e}. Using {noise_multiplier}")

        privacy_engine = PrivacyEngine()

        # =====================================================================
        # [IMPORTANT] poisson_sampling=False:
        #   - Do not replace DataLoader; keep DistributedSampler
        #   - Equal batch counts across GPUs; avoid NCCL deadlock
        #   - Privacy accounting uses uniform sampling mode
        # =====================================================================
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            poisson_sampling=False,
        )

        log_info(
            f"DP: noise_multiplier={noise_multiplier:.4f}, "
            f"max_grad_norm={max_grad_norm}, target ε={target_epsilon}, δ={target_delta}"
        )

    # -------------------------------------------------------------------------
    # Scheduler
    # -------------------------------------------------------------------------
    grad_accum_steps = train_cfg.get("gradient_accumulation_steps", 16)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = int(train_cfg.get("warmup_steps", 500))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # -------------------------------------------------------------------------
    # W&B (rank 0 only)
    # -------------------------------------------------------------------------
    use_wandb = WANDB_AVAILABLE and config.get("wandb_project") and is_main_process()
    if use_wandb:
        wandb.init(
            project=config["wandb_project"],
            group=config.get("wandb_group", None),
            name=config.get("run_name", None),
            config=config,
        )

    # -------------------------------------------------------------------------
    # Print info
    # -------------------------------------------------------------------------
    log_info("=" * 60)
    log_info(f"  Num examples              = {len(train_dataset)}")
    log_info(f"  Num epochs                = {num_epochs}")
    log_info(f"  World size                = {world_size}")
    log_info(f"  Global batch size         = {global_batch_size}")
    log_info(f"  Per-GPU batch size        = {batch_size_per_gpu}")
    log_info(f"  Physical batch size       = {physical_batch_size}")
    log_info(f"  Steps per epoch           = {steps_per_epoch}")
    log_info(f"  Total steps               = {total_steps}")
    log_info(f"  Warmup steps              = {warmup_steps}")
    log_info(f"  Learning rate             = {lr}")
    log_info(f"  DP enabled                = {dp_enabled}")
    log_info(f"  Mask token id             = {mask_token_id}")
    log_info(f"  Max seq length            = {max_length}")
    log_info("=" * 60)

    global_step = 0
    best_val_loss = float("inf")

    # =========================================================================
    # Training Loop
    # =========================================================================
    for epoch in range(num_epochs):
        model.train()
        train_sampler.set_epoch(epoch)  # DDP: reshuffle each epoch
        # If Opacus wrapped the DataLoader, also set epoch on the inner sampler
        if hasattr(train_loader, 'dataset') and hasattr(train_loader.dataset, 'set_epoch'):
            train_loader.dataset.set_epoch(epoch)
        epoch_loss = 0.0
        epoch_steps = 0

        if dp_enabled:
            with BatchMemoryManager(
                data_loader=train_loader,
                max_physical_batch_size=physical_batch_size,
                optimizer=optimizer,
            ) as memory_safe_loader:

                pbar = tqdm(
                    memory_safe_loader,
                    desc=f"Epoch {epoch+1}/{num_epochs}",
                    disable=not is_main_process(),
                )
                for batch in pbar:
                    input_ids = batch[0].to(device)
                    attention_mask = batch[1].to(device)

                    loss = compute_masked_diffusion_loss(
                        model, input_ids, attention_mask, mask_token_id
                    )
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

                    loss_val = loss.item()
                    epoch_loss += loss_val
                    epoch_steps += 1
                    global_step += 1

                    if is_main_process():
                        postfix = {"loss": f"{loss_val:.4f}", "avg": f"{epoch_loss/epoch_steps:.4f}"}
                        try:
                            postfix["lr"] = f"{scheduler.get_last_lr()[0]:.2e}"
                        except Exception:
                            pass
                        if privacy_engine:
                            try:
                                postfix["ε"] = f"{privacy_engine.get_epsilon(target_delta):.2f}"
                            except Exception:
                                pass
                        pbar.set_postfix(postfix)

                    if use_wandb and global_step % 10 == 0:
                        log_dict = {
                            "train/loss": loss_val,
                            "train/avg_loss": epoch_loss / epoch_steps,
                            "train/epoch": epoch + 1,
                            "train/global_step": global_step,
                        }
                        try:
                            log_dict["train/lr"] = scheduler.get_last_lr()[0]
                        except Exception:
                            pass
                        if privacy_engine:
                            try:
                                log_dict["privacy/epsilon"] = privacy_engine.get_epsilon(target_delta)
                            except Exception:
                                pass
                        wandb.log(log_dict, step=global_step)

                    del input_ids, attention_mask, loss
                    if global_step % 50 == 0:
                        torch.cuda.empty_cache()
        else:
            # Non-DP: standard DDP training
            pbar = tqdm(
                enumerate(train_loader), total=len(train_loader),
                desc=f"Epoch {epoch+1}/{num_epochs}",
                disable=not is_main_process(),
            )
            optimizer.zero_grad()

            for batch_idx, batch in pbar:
                input_ids = batch[0].to(device)
                attention_mask = batch[1].to(device)

                loss = compute_masked_diffusion_loss(
                    model, input_ids, attention_mask, mask_token_id
                )
                (loss / grad_accum_steps).backward()

                epoch_loss += loss.item()
                epoch_steps += 1

                if (batch_idx + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                if is_main_process():
                    pbar.set_postfix(loss=f"{loss.item():.4f}")

        # -----------------------------------------------------------------
        # Epoch end — sync all ranks before eval/save
        # -----------------------------------------------------------------
        if dist.is_initialized():
            dist.barrier()

        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        log_info(f"Epoch {epoch+1} - Avg Train Loss: {avg_epoch_loss:.4f}")

        if dp_enabled and privacy_engine:
            try:
                eps = privacy_engine.get_epsilon(target_delta)
                log_info(f"  Privacy budget: ε = {eps:.4f}, δ = {target_delta}")
            except Exception:
                pass

        if device.type == "cuda":
            log_all(f"  GPU {local_rank} memory: {torch.cuda.memory_allocated(device)/1e9:.2f} GB")

        # Evaluation — all ranks run eval (idle ranks can trigger NCCL timeout)
        # Only rank 0 makes checkpoint decisions
        val_loss = None
        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device, mask_token_id)
            log_info(f"  Val Loss: {val_loss:.4f}")

            if use_wandb:
                wandb.log({"eval/loss": val_loss, "eval/epoch": epoch + 1}, step=global_step)

        # Sync after eval
        if dist.is_initialized():
            dist.barrier()

        # Save (rank 0 only)
        if is_main_process():
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, tokenizer, config, output_dir / "best", epoch)
                log_info(f"  New best model (val_loss={val_loss:.4f})")

            save_strategy = train_cfg.get("save_strategy", "epoch")
            if save_strategy == "epoch":
                ckpt_dir = output_dir / f"checkpoint-epoch-{epoch+1}"
                save_checkpoint(model, tokenizer, config, ckpt_dir, epoch)
                log_info(f"  Checkpoint saved to {ckpt_dir}")

                save_limit = int(train_cfg.get("save_total_limit", -1))
                if save_limit > 0:
                    cleanup_checkpoints(output_dir, save_limit)

        # Sync after save
        if dist.is_initialized():
            dist.barrier()

        torch.cuda.empty_cache()
        gc.collect()

    # -------------------------------------------------------------------------
    # Final save
    # -------------------------------------------------------------------------
    if is_main_process():
        save_checkpoint(model, tokenizer, config, output_dir / "final", num_epochs - 1)

        if config["lora"].get("save_merged_model_at_end", False):
            log_info("Merging LoRA weights...")
            save_merged_model(model, tokenizer, config, output_dir / "merged")

    log_info("Training complete!")

    if dp_enabled and privacy_engine:
        log_info(f"Final ε = {privacy_engine.get_epsilon(target_delta):.4f}, δ = {target_delta}")

    if use_wandb:
        wandb.finish()


# =============================================================================
# Evaluation
# =============================================================================
@torch.no_grad()
def evaluate(model, val_loader, device, mask_token_id):
    actual_model = unwrap_model(model)
    actual_model.eval()

    total_loss = 0.0
    total_steps = 0

    for batch in tqdm(val_loader, desc="Evaluating", leave=False, disable=not is_main_process()):
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)

        batch_size, seq_len = input_ids.shape
        t = torch.full((batch_size, 1), 0.5, device=device)
        noisy_ids, mask_indices = forward_process(input_ids, mask_token_id, t, attention_mask)
        valid_mask = mask_indices & attention_mask.bool()

        outputs = actual_model(input_ids=noisy_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

        if valid_mask.sum() > 0:
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), input_ids.view(-1), reduction="none"
            ).view(batch_size, seq_len)
            ce_loss = ce_loss * valid_mask.float()
            masked_counts = valid_mask.float().sum(dim=1).clamp(min=1)
            total_loss += (ce_loss.sum(dim=1) / masked_counts).mean().item()

        total_steps += 1

        del input_ids, attention_mask, noisy_ids, logits
        torch.cuda.empty_cache()

    model.train()
    return total_loss / max(total_steps, 1)


# =============================================================================
# Checkpointing
# =============================================================================
def save_checkpoint(model, tokenizer, config, save_dir, epoch):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    actual_model = unwrap_model(model)
    if isinstance(actual_model, PeftModel):
        actual_model.save_pretrained(str(save_dir))
    else:
        actual_model.save_pretrained(str(save_dir))

    tokenizer.save_pretrained(str(save_dir))

    meta = {"epoch": epoch, "config": config}
    with open(save_dir / "training_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)


def save_merged_model(model, tokenizer, config, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    actual_model = unwrap_model(model)
    if isinstance(actual_model, PeftModel):
        merged = actual_model.merge_and_unload()
        merged.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
        log_info(f"Merged model saved to {save_dir}")
    else:
        actual_model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))


def cleanup_checkpoints(output_dir, save_limit):
    output_dir = Path(output_dir)
    ckpt_dirs = sorted(
        [d for d in output_dir.iterdir() if d.is_dir() and "checkpoint-epoch" in d.name],
        key=lambda x: int(x.name.split("-")[-1]),
    )
    import shutil
    while len(ckpt_dirs) > save_limit:
        old = ckpt_dirs.pop(0)
        shutil.rmtree(old)
        log_info(f"Removed old checkpoint: {old}")


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="DP-LoRA for LLaDA (v3 DDP)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mask_token_id", type=int, default=None)
    args = parser.parse_args()

    local_rank = setup_distributed()
    config = load_config(args.config)

    if args.mask_token_id is not None:
        global MASK_TOKEN_ID
        MASK_TOKEN_ID = args.mask_token_id

    try:
        train(config, local_rank)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()