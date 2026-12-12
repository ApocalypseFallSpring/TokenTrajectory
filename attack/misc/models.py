"""Model management and initialization for the MIA framework."""

import logging
import torch
from typing import Optional, Tuple
from transformers import AutoTokenizer, AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from peft import PeftModel


_CAUSAL_LM_TYPES = {
    "gpt2", "gpt", "gpt_neo", "gpt_neox", "gptj",
    "llama", "mistral", "qwen2", "phi", "falcon", "opt", "bloom",
}


class ModelManager:
    """Manages model initialization and configuration."""

    @staticmethod
    def is_causal_lm_config(config) -> bool:
        model_type = getattr(config, "model_type", None)
        if model_type in _CAUSAL_LM_TYPES:
            return True
        arches = getattr(config, "architectures", None) or []
        return any(
            ("ForCausalLM" in a) or a.endswith("LMHeadModel")
            for a in arches
        )

    @staticmethod
    def _patch_model_class_compat(model_class):
        """Patch custom model classes for newer transformers compatibility."""
        if model_class is None:
            return

        if not hasattr(model_class, "all_tied_weights_keys"):
            model_class.all_tied_weights_keys = {}

        original_tie_weights = getattr(model_class, "tie_weights", None)
        if callable(original_tie_weights) and not getattr(model_class, "_tie_weights_compat_patched", False):
            def _tie_weights_compat(self, *args, **kwargs):
                try:
                    return original_tie_weights(self, *args, **kwargs)
                except TypeError:
                    return original_tie_weights(self)

            model_class.tie_weights = _tie_weights_compat
            model_class._tie_weights_compat_patched = True

        original_init = getattr(model_class, "__init__", None)
        if callable(original_init) and not getattr(model_class, "_init_compat_patched", False):
            def _init_compat(self, config, *args, **kwargs):
                kwargs.pop("weights_only", None)
                kwargs.pop("attn_implementation", None)
                kwargs.pop("low_cpu_mem_usage", None)
                return original_init(self, config, *args, **kwargs)

            model_class.__init__ = _init_compat
            model_class._init_compat_patched = True

    @staticmethod
    def register_custom_models():
        """Register custom models with HuggingFace AutoClasses."""
        from trainer.model.llada.configuration_llada import LLaDAConfig
        from trainer.model.llada.modeling_llada import LLaDAModelLM
        from trainer.model.dream.configuration_dream import DreamConfig
        from trainer.model.dream.modeling_dream import DreamModel

        ModelManager._patch_model_class_compat(LLaDAModelLM)
        ModelManager._patch_model_class_compat(DreamModel)

        AutoConfig.register("llada", LLaDAConfig)
        AutoModel.register(LLaDAConfig, LLaDAModelLM)
        AutoConfig.register("Dream", DreamConfig)
        AutoModel.register(DreamConfig, DreamModel)
        logging.info("Custom models registered successfully")

    @staticmethod
    def init_model(model_name: str, tokenizer_name: str, device: torch.device,
                   lora_adapter_path: Optional[str] = None) -> Tuple:
        """Initialize the model and tokenizer."""
        # Accept both torch.device and string (e.g. "cpu" / "cuda") from YAML configs.
        if not isinstance(device, torch.device):
            device = torch.device(device)

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        remote_model_class = None

        auto_map = getattr(config, "auto_map", None)
        if isinstance(auto_map, dict) and auto_map.get("AutoModel"):
            remote_model_class = get_class_from_dynamic_module(
                auto_map["AutoModel"],
                model_name,
                trust_remote_code=True,
            )
            ModelManager._patch_model_class_compat(remote_model_class)

        if hasattr(config, "architectures") and config.architectures:
            architecture_name = config.architectures[0]
            model_class = None

            try:
                model_class = AutoModel._model_mapping[type(config)]
            except KeyError:
                extra_content = getattr(AutoModel._model_mapping, "_extra_content", {})
                model_class = extra_content.get(type(config))

            if model_class is not None and getattr(model_class, "__name__", None) == architecture_name:
                ModelManager._patch_model_class_compat(model_class)

        is_causal = ModelManager.is_causal_lm_config(config)
        # Causal refs (e.g. GPT-2 Medium) are small; keep them on one device so they
        # do not fight diffusion targets that already use device_map=auto.
        use_auto_device_map = (
            (not is_causal)
            and device.type == "cuda"
            and torch.cuda.device_count() > 1
        )

        load_kwargs = {
            "trust_remote_code": True,
            "attn_implementation": "eager",
            # Avoid meta-device loading path that can trigger incompatibility
            # with custom model wrappers in some transformers versions.
            "low_cpu_mem_usage": False,
        }

        if use_auto_device_map:
            # Shard model across multiple GPUs instead of placing full weights on cuda:0.
            load_kwargs["device_map"] = "auto"
            load_kwargs["low_cpu_mem_usage"] = True

        def _load_pretrained(kwargs):
            if remote_model_class is not None:
                return remote_model_class.from_pretrained(model_name, **kwargs)
            if is_causal:
                return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            return AutoModel.from_pretrained(model_name, **kwargs)

        model = None
        try:
            model = _load_pretrained(load_kwargs)
        except (TypeError, ValueError) as exc:
            # If device_map fails (e.g., ZeRO checkpoint with tensor shape mismatch),
            # retry without device_map on single GPU
            if use_auto_device_map:
                logging.warning(
                    "Model %s failed to load with device_map=auto (%s). Retrying without device_map.",
                    model_name,
                    exc,
                )
                fallback_kwargs = {
                    "trust_remote_code": True,
                    "attn_implementation": "eager",
                    "low_cpu_mem_usage": False,
                }
                try:
                    model = _load_pretrained(fallback_kwargs)
                except Exception as e2:
                    logging.error(f"Fallback loading also failed: {e2}")
                    raise
            else:
                logging.warning(
                    "Model %s does not support some optional loading kwargs (%s). Retrying with plain from_pretrained.",
                    model_name,
                    exc,
                )
                plain = {"trust_remote_code": True}
                model = _load_pretrained(plain)

        logging.info(f"Base model {model_name} loaded. Type: {type(model).__name__}")

        if lora_adapter_path:
            logging.info(f"Loading LoRa adapter from: {lora_adapter_path}")
            if not use_auto_device_map:
                model = model.to(device)
            model = PeftModel.from_pretrained(model, lora_adapter_path)
            logging.info("LoRa adapter applied successfully")

        if not use_auto_device_map:
            model = model.to(device)
        else:
            logging.info("Using device_map=auto for multi-GPU sharded inference.")

        model.eval()

        # if torch.cuda.device_count() > 1 and not isinstance(model, torch.nn.DataParallel):
        #     logging.info(f"Wrapping model with DataParallel for {torch.cuda.device_count()} GPUs")
        #     model = torch.nn.DataParallel(model)

        return model, tokenizer, device

    @staticmethod
    def get_model_nll_params(model) -> Tuple[bool, int]:
        """Determine model-specific NLL parameters."""
        unwrapped_model = model

        if isinstance(unwrapped_model, torch.nn.DataParallel):
            unwrapped_model = unwrapped_model.module
        if PeftModel is not None and isinstance(unwrapped_model, PeftModel):
            unwrapped_model = unwrapped_model.base_model.model

        determined_shift_logits = False
        determined_mask_id = 126336

        if hasattr(unwrapped_model, 'config') and hasattr(unwrapped_model.config, 'model_type'):
            model_type = unwrapped_model.config.model_type
            logging.info(f"Detected model_type: '{model_type}' from loaded model's config")

            if model_type == "Dream":
                determined_shift_logits = True
                determined_mask_id = 151666
        else:
            logging.warning("Could not determine model_type from model config. Using defaults.")

        logging.info(f"NLL params: shift_logits={determined_shift_logits}, mask_id={determined_mask_id}")
        return determined_shift_logits, determined_mask_id