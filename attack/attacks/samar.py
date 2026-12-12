import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import re
import gc
from attacks import AbstractAttack
from attack.attacks.utils import get_model_nll_params
from attack.misc.models import ModelManager


class SamarAttack(AbstractAttack):
    def __init__(self, name: str, model, tokenizer, config, device: torch.device):
        super().__init__(name, model, tokenizer, config, device)

        self.num_steps = int(config.get("steps", 4))
        self.max_length = int(config.get("max_length", 512))
        self.subset_size = int(config.get("subset_size", 5))
        self.num_subsets = int(config.get("num_subsets", 128))
        self.rng = np.random.default_rng(config.get("seed", 42))
        self.min_mask_frac = float(config.get("min_mask_frac", 0.05))
        self.max_mask_frac = float(config.get("max_mask_frac", 0.50))

        self.main_device = device 

        self.target_mask_id, self.target_shift_logits = get_model_nll_params(self.model)

        ref_model_path = config.get('reference_model_path')
        self.ref_model, self.ref_tokenizer, _ = ModelManager.init_model(
            ref_model_path, ref_model_path, torch.device("cpu")
        )
        self.ref_mask_id, self.ref_shift_logits = get_model_nll_params(self.ref_model)

        self.model.eval()
        self.ref_model.eval()

    def _get_alignment(self, text, tokenizer, max_len):
        try:
            encoding = tokenizer(text, return_offsets_mapping=True, padding=False,
                                 truncation=True, max_length=max_len, add_special_tokens=True)
            input_ids = encoding['input_ids']
            offsets = encoding['offset_mapping']
        except NotImplementedError:
            encoding = tokenizer(text, padding=False, truncation=True,
                                 max_length=max_len, add_special_tokens=True)
            input_ids = encoding['input_ids']
            offsets = []
            tokens = tokenizer.convert_ids_to_tokens(input_ids)
            curr = 0
            for t in tokens:
                clean = t.replace('Ġ', ' ').replace(' ', ' ').replace('##', '').strip()
                if not clean:
                    offsets.append((curr, curr + 1))
                    curr += 1
                    continue
                start = text.find(clean, curr)
                if start != -1:
                    end = start + len(clean)
                    offsets.append((start, end))
                    curr = end
                else:
                    offsets.append((curr, curr))

        words_iter = re.finditer(r'\S+', text)
        word_spans = [m.span() for m in words_iter]
        word_to_tokens = [[] for _ in range(len(word_spans))]
        for t_idx, (t_start, t_end) in enumerate(offsets):
            if t_start == 0 and t_end == 0: continue
            for w_idx, (w_start, w_end) in enumerate(word_spans):
                if max(t_start, w_start) < min(t_end, w_end):
                    word_to_tokens[w_idx].append(t_idx)
                    break
        valid_indices = [i for i, v in enumerate(word_to_tokens) if len(v) > 0]
        return torch.tensor(input_ids), [word_to_tokens[i] for i in valid_indices]

    def _flush(self):
        gc.collect()
        torch.cuda.empty_cache()

    def run(self, dataset):
        texts = dataset['text']
        n = len(texts)

        all_t_ids, all_t_w2t = [], []
        all_r_ids, all_r_w2t = [], []
        all_word_masks = []

        print("Preprocessing alignments and masks...")
        for text in tqdm(texts, desc="Aligning"):
            t_ids, t_w2t = self._get_alignment(text, self.tokenizer, self.max_length)
            r_ids, r_w2t = self._get_alignment(text, self.ref_tokenizer, self.max_length)
            num_words = min(len(t_w2t), len(r_w2t))

            masks_per_step = []
            word_mask = np.zeros(num_words, dtype=bool)
            for step in range(self.num_steps):
                frac = self.min_mask_frac + (self.max_mask_frac - self.min_mask_frac) * (
                            step / max(1, self.num_steps - 1))
                desired = max(1, int(round(frac * num_words)))
                if desired > word_mask.sum():
                    unmasked = np.where(~word_mask)[0]
                    new_idx = self.rng.choice(unmasked, size=min(desired - word_mask.sum(), len(unmasked)),
                                              replace=False)
                    word_mask[new_idx] = True
                masks_per_step.append(np.where(word_mask)[0].tolist())

            all_t_ids.append(t_ids)
            all_t_w2t.append(t_w2t)
            all_r_ids.append(r_ids)
            all_r_w2t.append(r_w2t)
            all_word_masks.append(masks_per_step)

        print(f"Phase 1: Computing Target Model (LLaDA) losses on {self.main_device}...")
        self.model.to(self.main_device)
        target_word_losses = [[] for _ in range(n)]

        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
            for i in tqdm(range(n), desc="Target Forward"):
                t_ids = all_t_ids[i].unsqueeze(0).to(self.main_device)
                for step in range(self.num_steps):
                    masked_t = t_ids.clone()
                    m_idx = all_word_masks[i][step]
                    for w_idx in m_idx:
                        for t_idx in all_t_w2t[i][w_idx]:
                            masked_t[0, t_idx] = self.target_mask_id

                    logits = self.model(masked_t)
                    logits = logits.logits if hasattr(logits, 'logits') else logits[0]
                    if self.target_shift_logits:
                        logits = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)

                    ce = F.cross_entropy(logits[0].float(), t_ids[0], reduction='none').cpu().numpy()
                    step_w_losses = {w_idx: np.sum(ce[all_t_w2t[i][w_idx]]) for w_idx in m_idx}
                    target_word_losses[i].append(step_w_losses)

        self.model.to("cpu")
        self._flush()

        print(f"Phase 2: Computing Reference Model (Dream) losses on {self.main_device}...")
        self.ref_model.to(self.main_device)
        ref_word_losses = [[] for _ in range(n)]

        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
            for i in tqdm(range(n), desc="Ref Forward"):
                r_ids = all_r_ids[i].unsqueeze(0).to(self.main_device)
                for step in range(self.num_steps):
                    masked_r = r_ids.clone()
                    m_idx = all_word_masks[i][step]
                    for w_idx in m_idx:
                        for t_idx in all_r_w2t[i][w_idx]:
                            masked_r[0, t_idx] = self.ref_mask_id

                    logits = self.ref_model(masked_r)
                    logits = logits.logits if hasattr(logits, 'logits') else logits[0]
                    if self.ref_shift_logits:
                        logits = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)

                    ce = F.cross_entropy(logits[0].float(), r_ids[0], reduction='none').cpu().numpy()
                    step_w_losses = {w_idx: np.sum(ce[all_r_w2t[i][w_idx]]) for w_idx in m_idx}
                    ref_word_losses[i].append(step_w_losses)

        self.ref_model.to("cpu")
        self._flush()

        print("Phase 3: Final Aggregation...")
        final_scores = []
        for i in range(n):
            step_scores = []
            for step in range(self.num_steps):
                m_idx = all_word_masks[i][step]
                if not m_idx: continue

                t_vals = np.array([target_word_losses[i][step][w] for w in m_idx])
                r_vals = np.array([ref_word_losses[i][step][w] for w in m_idx])

                s_size = min(self.subset_size, len(m_idx))
                subsets = [self.rng.choice(len(m_idx), s_size, replace=False) for _ in range(self.num_subsets)]
                t_sums = np.array([t_vals[s].sum() for s in subsets])
                r_sums = np.array([r_vals[s].sum() for s in subsets])
                step_scores.append(np.mean(r_sums > t_sums))

            if not step_scores:
                final_scores.append(0.5)
            else:
                weights = 1.0 / (np.arange(len(step_scores)) + 1)
                final_scores.append(float(np.average(step_scores, weights=weights / weights.sum())))

        return dataset.add_column(self.name, final_scores)