import os
import argparse
import torch

from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

try:
    from safetensors.torch import load_file
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False


def inspect_saved_model(save_path: str, max_items: int = 20):
    """Inspect saved safetensors weights for empty tensors (torch.Size([0]))."""
    model_file = os.path.join(save_path, "model.safetensors")
    if not os.path.exists(model_file):
        print(f"[WARN] {model_file} not found, skip safetensors inspection.")
        return

    if not SAFETENSORS_AVAILABLE:
        print("[WARN] safetensors is not installed, skip inspection.")
        return

    print(f"[INFO] Inspecting saved model weights: {model_file}")
    sd = load_file(model_file)

    bad_count = 0
    for i, (k, v) in enumerate(sd.items()):
        print(f"{i:03d} | {k} | shape={tuple(v.shape)} | dtype={v.dtype}")
        if tuple(v.shape) == (0,):
            bad_count += 1
        if i + 1 >= max_items:
            break

    if bad_count > 0:
        print(f"[ERROR] Found {bad_count} empty tensors (shape [0]) in first {max_items} weights.")
    else:
        print("[INFO] No empty tensors found in inspected weights.")


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model and save merged model.")
    parser.add_argument("--base_model_path", type=str, required=True, help="Path to the original base model")
    parser.add_argument("--adapter_path", type=str, required=True, help="Path to the saved LoRA adapter directory")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the merged full model")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Optional tokenizer path, default=base_model_path")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32", "auto"])
    parser.add_argument("--trust_remote_code", action="store_true", help="Enable trust_remote_code")
    parser.add_argument("--save_tokenizer_from", type=str, default="base", choices=["base", "adapter"],
                        help="Save tokenizer from base model path or adapter path")
    args = parser.parse_args()

    tokenizer_path = args.tokenizer_path if args.tokenizer_path is not None else args.base_model_path

    if args.dtype == "float16":
        torch_dtype = torch.float16
    elif args.dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "float32":
        torch_dtype = torch.float32
    else:
        torch_dtype = "auto"

    os.makedirs(args.output_path, exist_ok=True)

    print("=" * 80)
    print("[INFO] Loading tokenizer...")
    print(f"[INFO] tokenizer_path = {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=args.trust_remote_code
    )

    print("=" * 80)
    print("[INFO] Loading base model...")
    print(f"[INFO] base_model_path = {args.base_model_path}")
    print(f"[INFO] torch_dtype = {torch_dtype}")

    base_model = AutoModel.from_pretrained(
        args.base_model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch_dtype,
        device_map=None,   # avoid DeepSpeed wrapping
        attn_implementation="eager",
    )

    print("=" * 80)
    print("[INFO] Loading PEFT adapter...")
    print(f"[INFO] adapter_path = {args.adapter_path}")

    model = PeftModel.from_pretrained(base_model, args.adapter_path)

    print("=" * 80)
    print("[INFO] Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()

    # Move to CPU before saving to avoid device-related save issues
    print("[INFO] Moving merged model to CPU before saving...")
    merged_model = merged_model.cpu()

    print("=" * 80)
    print(f"[INFO] Saving merged model to: {args.output_path}")
    merged_model.save_pretrained(args.output_path, safe_serialization=True)

    if args.save_tokenizer_from == "base":
        tokenizer.save_pretrained(args.output_path)
    else:
        adapter_tokenizer = AutoTokenizer.from_pretrained(
            args.adapter_path,
            trust_remote_code=args.trust_remote_code
        )
        adapter_tokenizer.save_pretrained(args.output_path)

    print("[INFO] Merged model saved successfully.")

    print("=" * 80)
    inspect_saved_model(args.output_path, max_items=20)
    print("=" * 80)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
