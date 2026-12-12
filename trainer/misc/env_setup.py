import os
import logging
from typing import Dict, Any
import torch.distributed as dist

logger = logging.getLogger(__name__)

def setup_environment(config: Dict[str, Any], args) -> None:
    """
    Set environment variables for W&B and any other environment-level settings.
    """
    os.environ["WANDB_PROJECT"] = config["wandb_project"]
    os.environ["WANDB_RUN_GROUP"] = config["wandb_group"]
    logger.info("Environment variables for W&B are set.")

    if "LOCAL_RANK" in os.environ:
        # RTX 40xx compatibility: disable NCCL P2P/IB fast paths unless user already set them.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.8")
        logger.info(
            "NCCL compatibility env set: NCCL_P2P_DISABLE=%s, NCCL_IB_DISABLE=%s",
            os.environ.get("NCCL_P2P_DISABLE"),
            os.environ.get("NCCL_IB_DISABLE"),
        )
        logger.info("CUDA allocator config: %s", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
        if not dist.is_available():
            logger.warning("torch.distributed is not available; skip process group init.")
            return

        if dist.is_initialized():
            logger.info("torch.distributed is already initialized; skip duplicate init.")
            return

        logger.info(f"Initializing torch.distributed with backend='{args.dist_backend}'")
        dist.init_process_group(backend=args.dist_backend, init_method="env://")


def prepare_save_paths(base_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare and update output/log paths in the config based on base_path.
    """
    abs_base_path = os.path.abspath(base_path)
    config["training"]["output_dir"] = os.path.join(abs_base_path, config["training"]["output_dir"])
    config["training"]["logging_dir"] = os.path.join(config["training"]["output_dir"], "logs")
    os.makedirs(config["training"]["output_dir"], exist_ok=True)
    os.makedirs(config["training"]["logging_dir"], exist_ok=True)
    os.makedirs(os.path.join(config["training"]["output_dir"], "ckpts"), exist_ok=True)

    logger.info(
        "Output directories set to: %s (base), %s (logs)",
        config["training"]["output_dir"],
        config["training"]["logging_dir"],
    )
    return config
