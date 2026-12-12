from attacks import AbstractAttack
from attacks.utils import batch_nlloss, compute_nlloss
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F
import numpy as np
from attack.misc.models import ModelManager
def _get_model_device(model):
    m = model.module if isinstance(model, torch.nn.DataParallel) else model
    device = next(m.parameters()).device
    #logging.info(f"Model loaded on device: {device}")
    return device

def _get_vocab_size(model):
    m = model.module if isinstance(model, torch.nn.DataParallel) else model
    return m.config.vocab_size
# import #logging

#logging.basicConfig(level=#logging.INFO)

class RatioAttack(AbstractAttack):
    def __init__(self, name, model, tokenizer, config, device):
        super().__init__(name, model, tokenizer, config, device)
        
        
        self.reference_model, self.reference_tokenizer = self._load_reference()

    def _load_reference(self):
        # Log the reference model path
        #logging.info("Loading reference model...")
        ModelManager.register_custom_models()

        ref_device = self.config.get("reference_device", "cpu")
        if not isinstance(ref_device, torch.device):
            ref_device = torch.device(ref_device)
        self.reference_device = ref_device

        reference_model, reference_tokenizer, device = ModelManager.init_model(
            self.config['reference_model_path'],
            self.config['reference_model_path'],
            ref_device,
        )
        self.reference_device = device
        print("Model loaded")

        # reference_model = AutoModelForCausalLM.from_pretrained(
        #     self.config['reference_model_path'],
        #     self.config['reference_device'],
        #     trust_remote_code=True
        # )
        # reference_tokenizer = AutoTokenizer.from_pretrained(self.config['reference_model_path'],
        #                                                         trust_remote_code=True,
        #                                                          )
        # reference_tokenizer.pad_token = reference_tokenizer.eos_token
        
        #logging.info(f"Reference model loaded: {self.config['reference_model_path']}")
        return reference_model, reference_tokenizer

    def _compute_loss_fp32(self, model, input_ids, attention_mask):
        dev = _get_model_device(model)

        input_ids = input_ids.to(device=dev, dtype=torch.long)

        # 2D mask for loss ([bs, T])
        loss_mask_2d = attention_mask.to(device=dev, dtype=torch.bool)

        # 4D mask for SDPA ([bs, 1, 1, T])
        attn_mask_4d = loss_mask_2d[:, None, None, :]

        vocab_size = _get_vocab_size(model)

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask_4d, 
                    use_cache=False,
                    return_dict=True
                )
                logits = outputs.logits

        # shift
        shift_logits = logits[:, :-1, :]          # [bs, T-1, V]
        shift_targets = input_ids[:, 1:]          # [bs, T-1]
        shift_mask = loss_mask_2d[:, :-1]         # [bs, T-1]  (bool)

        shift_targets = shift_targets.masked_fill(~shift_mask, -100)

        per_token_loss = F.cross_entropy(
            shift_logits.reshape(-1, vocab_size).float(),
            shift_targets.reshape(-1),
            reduction="none",
            ignore_index=-100
        ).view(input_ids.size(0), -1)

        denom = shift_mask.long().sum(dim=1).clamp_min(1)
        loss_per_sample = per_token_loss.sum(dim=1) / denom

        return loss_per_sample.detach().cpu().numpy()



    def _compute_loss_fp32_llad(self, model, input_ids, attention_mask):
        dev = _get_model_device(model)
        #logging.info(f"Computing loss on device: {dev}")
        
        input_ids = input_ids.to(device=dev, dtype=torch.long)
        attention_mask = attention_mask.to(device=dev, dtype=torch.long)
        
        # Log shapes of inputs to check if everything is correctly passed
        #logging.info(f"Input IDs shape: {input_ids.shape}")
        #logging.info(f"Attention mask shape: {attention_mask.shape}")
        
        vocab_size = _get_vocab_size(model)
        
        # Use mixed precision (bf16/fp16) for efficiency, log which dtype is being used
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        #logging.info(f"Using dtype: {amp_dtype}")
        
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True
                )
                logits = outputs.logits
                #logging.info(f"Logits shape: {logits.shape}")

        # Continue with loss calculation...
        # shift
        shift_logits = logits[:, :-1, :]          # [bs, T-1, V]
        shift_targets = input_ids[:, 1:]          # [bs, T-1]
        shift_mask = attention_mask[:, :-1]       # [bs, T-1]

        # Set padded targets to ignore_index
        shift_targets = shift_targets.masked_fill(shift_mask == 0, -100)

        # Cast to float only for loss to avoid keeping a full fp32 logits copy
        per_token_loss = F.cross_entropy(
            shift_logits.reshape(-1, vocab_size).float(),
            shift_targets.reshape(-1),
            reduction="none",
            ignore_index=-100
        ).view(input_ids.size(0), -1)             # [bs, T-1]

        # Per-sample mean loss over valid tokens
        denom = shift_mask.sum(dim=1).clamp_min(1)
        loss_per_sample = per_token_loss.sum(dim=1) / denom

        return loss_per_sample.detach().cpu().numpy()

    def _compute_loss_fp32_origin(self, model, input_ids, attention_mask):
        """Compute loss in float32 precision"""
        with torch.cuda.amp.autocast(enabled=False):
            try:
                input_ids = input_ids.to(dtype=torch.long)
                attention_mask = attention_mask.to(dtype=torch.long)

                input_ids = input_ids.to(model.device)
                attention_mask = attention_mask.to(model.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.to(dtype=torch.float32)
                
                if isinstance(model, torch.nn.DataParallel):
                    vocab_size = model.module.config.vocab_size
                else:
                    vocab_size = model.config.vocab_size
                
                shift_logits = logits[..., :-1, :].contiguous().view(-1, vocab_size)
                shift_targets = input_ids[..., 1:].contiguous()
                shift_attention_mask = attention_mask[..., :-1]
                
                shift_targets[shift_attention_mask == 0] = -100
                
                loss = F.cross_entropy(shift_logits, shift_targets.contiguous().view(-1), reduction="none")
                loss = loss.view(input_ids.shape[0], -1)
                loss = loss.sum(axis=1) / shift_attention_mask.sum(axis=1)
                
                result = loss.detach().cpu().numpy()
                
                # Clean up memory
                del outputs, logits, shift_logits, shift_targets, shift_attention_mask, loss
                torch.cuda.empty_cache()
                
                return result
            
            except RuntimeError as e:
                if "out of memory" in str(e):
                    torch.cuda.empty_cache()
                raise e

    def ratio_score(self, batch):
        target_tokenized = self.tokenizer.batch_encode_plus(
            batch["text"], 
            return_tensors='pt', 
            padding=True,
            truncation=True,
            max_length=512
        )
        reference_tokenized = self.reference_tokenizer.batch_encode_plus(
            batch["text"], 
            return_tensors='pt', 
            padding=True,
            truncation=True,
            max_length=512
        )
        
        target_losses = self._compute_loss_fp32(
            self.model,
            target_tokenized['input_ids'].to(self.device),
            target_tokenized['attention_mask'].to(self.device)
        )
        reference_losses = self._compute_loss_fp32(
            self.reference_model,
            reference_tokenized['input_ids'].to(self.reference_device),
            reference_tokenized['attention_mask'].to(self.reference_device)
        )
        
        scores = []
        for t_loss, r_loss in zip(target_losses, reference_losses):
            scores.append(-t_loss / r_loss)
            # log_ratio = np.log(np.maximum(-t_loss / r_loss, 1e-10)) 
            # scores.append(log_ratio)
        # Clean up memory
        del target_tokenized, reference_tokenized
        torch.cuda.empty_cache()
        
        return {self.name: scores}

    def extract_features(self, batch):
        # Target model loss
        target_tokenized = self.tokenizer.batch_encode_plus(batch["text"], return_tensors='pt', padding=True)
        target_losses = self._compute_loss_fp32(
            self.model,
            target_tokenized['input_ids'].to(self.device),
            target_tokenized['attention_mask'].to(self.device)
        )
        
        # Reference model loss
        reference_tokenized = self.reference_tokenizer.batch_encode_plus(batch["text"], return_tensors='pt', padding=True)
        reference_losses = self._compute_loss_fp32(
            self.reference_model,
            reference_tokenized['input_ids'].to(self.reference_device),
            reference_tokenized['attention_mask'].to(self.reference_device)
        )
        
        # Compute ratio feature
        ratio_feature = [-t_loss - r_loss for t_loss, r_loss in zip(target_losses, reference_losses)]
        return np.array(ratio_feature).reshape(-1, 1)

    def run(self, dataset: Dataset) -> Dataset:
        dataset = dataset.map(
            lambda x: self.ratio_score(x),
            batched=True,
            batch_size=self.config.get('batch_size', 4),  # Reduced default batch size
            new_fingerprint=f"{self.signature(dataset)}_v5",
        )
        return dataset