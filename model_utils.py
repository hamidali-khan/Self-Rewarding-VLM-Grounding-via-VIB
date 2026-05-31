"""
model_utils.py — VLM loading + the attention extraction hook system.

Two things live here:

  1. `load_vlm` — load Qwen2.5-VL with optional QLoRA, with sane Colab defaults.

  2. `AttentionExtractor` — forward-hook based capture of the per-head, per-layer
     pre-projection attention outputs O_{l,h} = A_{l,h} V_{l,h} (VIB-Probe Eq. 3),
     gathered at a configurable token position. Returns a tensor of shape
     (B, L, H, head_dim) ready for the VIB encoder.

Why we hook into o_proj's *input* rather than asking for `output_attentions=True`:

  - `output_attentions` returns the softmax attention weights A_{l,h} of shape
    (B, H, T, T_kv), NOT the post-V multiplication output we want. We need
    A_{l,h} @ V_{l,h} per head, which is exactly the *input* to o_proj
    (before the heads are concat-and-projected into hidden_size).

  - This matches VIB-Probe §3.1 Eq. 3 and Appendix B.2's stated probe input
    dimension ("attention head outputs across layers"), and avoids re-doing
    the matmul.

The hook is robust to:
  - Flash-attention (which doesn't materialize attention weights).
  - Eager attention (which does, but reshapes differently).
  - Models that route through varying attention implementations.

We register hooks on `model.language_model.layers[i].self_attn.o_proj` whose
INPUT tensor at runtime has shape (B, T, num_heads * head_dim) — we reshape it
to (B, T, num_heads, head_dim) on the fly.

GENERATION caveat: HuggingFace `generate()` calls forward many times (once per
generated token in non-cached mode, once per prompt + once per token in cached
mode). The hooks fire on every call; the captured tensor at any moment reflects
the *last forward pass*. For our use case we run a single full forward pass
over (prompt + completion) AFTER generation, with the completion fed in as
input ids — that gives one clean attention snapshot per (image, full sequence).
This is the path used by `extract_features_for_completion`.
"""
from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VLM loading
# ---------------------------------------------------------------------------
def _resolve_dtype(name: str) -> "torch.dtype":
    return {"bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32}[name]


def load_vlm(cfg, for_training: bool = False,
             init_adapter_path: Optional[str] = None):
    """
    Load Qwen2.5-VL with optional QLoRA wrapping.

    for_training=True: returns a PEFT model ready for GRPO/SFT.
    for_training=False: returns a frozen model for inference / attention extraction.

    init_adapter_path: optional path to a saved PEFT adapter. When set AND
        for_training=True, the LoRA layers are initialized from this adapter
        (typically a prior SFT checkpoint) instead of random — used for warm
        starting GRPO from SFT. The adapter's saved LoRA config (r, alpha,
        target_modules) takes precedence over cfg values.

    All weights live on the default CUDA device. Flash-attn is enabled when
    cfg.model.use_flash_attn is True and the package is importable.
    """
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
        BitsAndBytesConfig,
    )

    dtype = _resolve_dtype(cfg.model.dtype)

    bnb_cfg = None
    if cfg.model.use_qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    attn_impl = "flash_attention_2" if cfg.model.use_flash_attn else "sdpa"
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.model.model_id,
            torch_dtype=dtype,
            quantization_config=bnb_cfg,
            attn_implementation=attn_impl,
            device_map="auto",
        )
    except Exception as e:
        logger.warning(
            "load with %s failed (%s); retrying with sdpa", attn_impl, e
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.model.model_id,
            torch_dtype=dtype,
            quantization_config=bnb_cfg,
            attn_implementation="sdpa",
            device_map="auto",
        )
        attn_impl = "sdpa"

    # Smoke-forward: catch flash-attn forward-time interface drift before any
    # downstream caller hits it. If a tiny no-image forward fails, fall back
    # to SDPA by reloading the model. Cost: ~1s.
    if attn_impl == "flash_attention_2":
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(cfg.model.model_id)
            test_ids = tok("hello", return_tensors="pt").input_ids.to(
                next(model.parameters()).device
            )
            with torch.no_grad():
                _ = model.model.language_model(test_ids)
        except TypeError as e:
            if "must be callable" in str(e) or "_flash_attention_forward" in str(e):
                logger.warning(
                    "flash-attn forward is broken in this env (%s); "
                    "reloading with sdpa", e,
                )
                del model
                torch.cuda.empty_cache()
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    cfg.model.model_id,
                    torch_dtype=dtype,
                    quantization_config=bnb_cfg,
                    attn_implementation="sdpa",
                    device_map="auto",
                )
            else:
                raise
        except Exception as e:
            logger.debug("smoke-forward non-flash error (ignored): %s", e)

    processor = AutoProcessor.from_pretrained(cfg.model.model_id)

    if for_training and cfg.model.use_qlora:
        from peft import (LoraConfig, get_peft_model,
                          prepare_model_for_kbit_training, PeftModel)
        model = prepare_model_for_kbit_training(model)
        if init_adapter_path is not None:
            # Warm-start from a saved adapter (typically SFT). is_trainable
            # makes the loaded LoRA params requires_grad=True so GRPO can
            # continue training them.
            model = PeftModel.from_pretrained(
                model, init_adapter_path, is_trainable=True
            )
            logger.info("loaded LoRA init from %s (warm-start)",
                        init_adapter_path)
        else:
            lora_cfg = LoraConfig(
                r=cfg.model.lora_r,
                lora_alpha=cfg.model.lora_alpha,
                lora_dropout=cfg.model.lora_dropout,
                target_modules=cfg.model.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
        # Make sure LoRA params are trainable; everything else frozen.
        model.print_trainable_parameters()
    else:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

    return model, processor


# ---------------------------------------------------------------------------
# Token-position helpers — find tag boundaries in tokenized sequences
#
# Used by extract_features_for_completion to locate the "answer_end" position
# (the last token of </answer>) in generated rollouts. BPE-based tokenizers
# (Qwen2.5-VL included) tokenize "</answer>" differently depending on what
# character precedes it (whitespace, newline, letter). We enumerate the
# common variants and search for the last occurrence of any of them.
# ---------------------------------------------------------------------------
def _find_subseq_last(haystack: List[int], needle: List[int]) -> Optional[int]:
    """Return index i such that haystack[i:i+len(needle)] == needle, choosing
    the LAST such i. None if not found.

    Used for locating tag positions in tokenized sequences. We want the
    LAST occurrence because the model may emit a tag string in its CoT
    reasoning before producing the actual closing tag of its answer.
    """
    if not needle:
        return None
    n_h, n_n = len(haystack), len(needle)
    for i in range(n_h - n_n, -1, -1):
        if haystack[i:i + n_n] == needle:
            return i
    return None


def _tag_token_ids(tokenizer, tag_str: str) -> List[List[int]]:
    """Return candidate token-id sequences for `tag_str` as it may appear
    in a generated stream. BPE tokenizers split differently based on the
    preceding character; we enumerate three common variants.
    """
    variants = [
        tag_str,            # bare: "</answer>"
        " " + tag_str,      # space-prefixed
        "\n" + tag_str,     # newline-prefixed
    ]
    out: List[List[int]] = []
    for v in variants:
        try:
            ids = tokenizer(v, add_special_tokens=False)["input_ids"]
            if ids and ids not in out:
                out.append(ids)
        except Exception:
            continue
    return out


def _find_tag_close_position(
    input_ids_row,                  # 1-D tensor or list of ints
    tokenizer,
    tag_close_str: str,
) -> Optional[int]:
    """Find the LAST token position in `input_ids_row` corresponding to the
    end of `tag_close_str`. Returns None if the tag is not present in any
    of the BPE variants enumerated by `_tag_token_ids`.
    """
    ids = (input_ids_row.tolist()
           if hasattr(input_ids_row, "tolist")
           else list(input_ids_row))
    candidates = _tag_token_ids(tokenizer, tag_close_str)
    best_pos: Optional[int] = None
    for cand in candidates:
        match_start = _find_subseq_last(ids, cand)
        if match_start is None:
            continue
        # Position of the LAST token of the tag string.
        pos = match_start + len(cand) - 1
        if best_pos is None or pos > best_pos:
            best_pos = pos
    return best_pos


# ---------------------------------------------------------------------------
# Decoder layer access — Qwen2.5-VL exposes its decoder under different paths
# depending on whether QLoRA wrapped the model or not. We probe.
# ---------------------------------------------------------------------------
def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of decoder layers regardless of PEFT/quantization wrapping."""
    cands = [
        # PEFT-wrapped Qwen2.5-VL canonical
        "base_model.model.model.language_model.layers",
        "base_model.model.language_model.layers",
        # Direct Qwen2.5-VL — transformers exposes both paths in different versions
        "model.language_model.layers",
        "model.model.language_model.layers",
        # Generic fallbacks for other VLMs
        "language_model.model.layers",
        "model.model.layers",
        # Toy model (selftest)
        "model.language_model.layers",
    ]
    for path in cands:
        obj = model
        ok = True
        for attr in path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList):
            return obj
    raise RuntimeError(
        "Could not locate decoder layers in the model. "
        "Inspect `model` and adjust `_get_decoder_layers`."
    )


# ---------------------------------------------------------------------------
# AttentionExtractor
# ---------------------------------------------------------------------------
@dataclass
class ExtractedFeatures:
    """Container for one batch of extracted features.

    tensor: (B, L, H, head_dim)  — pre-projection per-head outputs at the
            configured token position.
    positions: (B,)              — token index per item used for extraction.
    """
    tensor: torch.Tensor
    positions: torch.Tensor


class AttentionExtractor:
    """
    Hook-based extraction of pre-projection per-head attention outputs.

    Usage:
        extractor = AttentionExtractor(model)
        with extractor.capture():
            outputs = model(**inputs)
        features = extractor.gather(positions=...)  # (B, L, H, head_dim)
    """

    def __init__(self, model: nn.Module, layer_indices: Optional[List[int]] = None):
        self.model = model
        self.layers = _get_decoder_layers(model)
        self.num_layers = len(self.layers)
        if layer_indices is None:
            layer_indices = list(range(self.num_layers))
        self.layer_indices = sorted(set(layer_indices))
        for li in self.layer_indices:
            if not (0 <= li < self.num_layers):
                raise ValueError(
                    f"layer index {li} out of range [0, {self.num_layers})"
                )
        # Per-layer captured tensor of shape (B, T, hidden) — input to o_proj.
        self._captured: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    # ---- hook plumbing ----
    def _make_hook(self, layer_idx: int):
        def hook(module: nn.Module, inputs, output):
            # `inputs[0]` is the input to o_proj: shape (B, T, hidden).
            # We do NOT modify, only capture (detach to avoid extra graph
            # retention; we only use it for the VIB reward, not for backprop).
            x = inputs[0]
            self._captured[layer_idx] = x.detach()
            return None     # forward hook return value ignored when None
        return hook

    @contextlib.contextmanager
    def capture(self):
        """Context manager: register hooks, run forward, hooks remove on exit."""
        self._captured = {}
        self._handles = []
        try:
            for li in self.layer_indices:
                attn = self.layers[li].self_attn
                if not hasattr(attn, "o_proj"):
                    raise RuntimeError(
                        f"layer {li} has no self_attn.o_proj — incompatible model"
                    )
                h = attn.o_proj.register_forward_hook(self._make_hook(li))
                self._handles.append(h)
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles = []

    # ---- gather features at chosen positions ----
    def gather(
        self,
        positions: torch.Tensor,
        num_heads: int,
        head_dim: int,
    ) -> ExtractedFeatures:
        """
        Build a (B, L, H, head_dim) tensor from captured per-layer (B, T, hidden).

        positions: (B,) long tensor of per-batch token indices to extract.
        num_heads, head_dim: model.config.num_attention_heads / head_dim. We do
            not infer because some Qwen variants store these under different
            names; the caller (which holds the config) passes them explicitly.
        """
        if not self._captured:
            raise RuntimeError(
                "AttentionExtractor.gather called with no captured tensors. "
                "Did you forget the `with extractor.capture():` context?"
            )

        # Validate all captured tensors have same B, T.
        sample = next(iter(self._captured.values()))
        B, T, H_total = sample.shape
        if H_total != num_heads * head_dim:
            raise ValueError(
                f"hidden mismatch: o_proj input has hidden={H_total} but "
                f"num_heads*head_dim = {num_heads * head_dim}"
            )
        if positions.shape != (B,):
            raise ValueError(
                f"positions must be shape ({B},) got {tuple(positions.shape)}"
            )
        if (positions < 0).any() or (positions >= T).any():
            raise ValueError(
                f"positions out of bounds [0, {T}); got min={positions.min()}, "
                f"max={positions.max()}"
            )

        # Stack layers in canonical order
        feats = []
        for li in self.layer_indices:
            x = self._captured[li]          # (B, T, num_heads*head_dim)
            x = x.view(B, T, num_heads, head_dim)
            # Index per-batch token position.
            # arange(B) ensures we pick row i with positions[i].
            idx = torch.arange(B, device=x.device)
            x_at_pos = x[idx, positions]     # (B, num_heads, head_dim)
            feats.append(x_at_pos)
        # Stack -> (B, L, H, head_dim)
        out = torch.stack(feats, dim=1)
        return ExtractedFeatures(tensor=out, positions=positions.cpu())


# ---------------------------------------------------------------------------
# Convenience: end-to-end "give me VIB-ready features for these completions"
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_features_for_completion(
    model,
    processor,
    extractor: AttentionExtractor,
    images: List[Any],
    questions: List[str],
    completions: List[str],
    cfg,
    feature_position: str = "last_answer",
) -> ExtractedFeatures:
    """
    Run a single forward pass over each (image, question + completion) pair
    and extract attention features at the configured token position.

    feature_position:
      - "answer_end":  last token of </answer> close tag (DEFAULT).
                       Per Phase 1 diagnostic D3 this gives stronger
                       correctness discrimination than last_answer on
                       multi-token CoT rollouts. Falls back to last_answer
                       per-item if </answer> is not found.
      - "last_answer": last non-pad token of the *completion* span
                       (pre-diagnostic default, kept for ablations).
      - "eos":         position of EOS in the input_ids (if present).

    Returns features with tensor shape (B, L, H, head_dim).
    """
    if not (len(images) == len(questions) == len(completions)):
        raise ValueError("images / questions / completions length mismatch")

    # Build chat-formatted prompts. Qwen2.5-VL chat template embeds the image
    # into the message; the processor handles tokenization + image processing.
    # Assistant content is wrapped as [{"type": "text", ...}] to match the SFT
    # adapter's schema (to_trl_vlm_sft_dataset) and avoid subtle template
    # divergence between training-time and reward-time forward passes.
    messages_batch = []
    for q, c in zip(questions, completions):
        messages_batch.append([
            {"role": "user",
             "content": [{"type": "image"},
                         {"type": "text", "text": q}]},
            {"role": "assistant",
             "content": [{"type": "text", "text": c}]},
        ])

    # Apply chat template. We add no generation prompt — the assistant turn
    # is already populated, so the full sequence is what the model would have
    # produced; we want attention over (prompt + completion).
    texts = [processor.apply_chat_template(m, tokenize=False,
                                          add_generation_prompt=False)
             for m in messages_batch]
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
    ).to(next(model.parameters()).device)

    # Decide position per item.
    input_ids = inputs["input_ids"]
    attn_mask = inputs["attention_mask"]
    B, T = input_ids.shape

    if feature_position == "last_answer":
        # Use last non-pad token of the full sequence (which corresponds to the
        # last token of the completion since assistant turn is at the end).
        seq_lens = attn_mask.sum(dim=1)        # (B,)
        positions = (seq_lens - 1).clamp(min=0)
    elif feature_position == "answer_end":
        # Find last token of </answer> per item. Fall back to last_answer
        # if not found. Track fallback rate at debug level; spike >20%
        # indicates the model isn't producing <answer>...</answer> tags
        # which is itself diagnostic.
        tok = processor.tokenizer
        positions_list: List[int] = []
        n_fallback = 0
        for b in range(B):
            seq_len = int(attn_mask[b].sum().item())
            ids_b = input_ids[b][:seq_len]
            p = _find_tag_close_position(ids_b, tok, "</answer>")
            if p is not None and 0 <= p < T:
                positions_list.append(int(p))
            else:
                positions_list.append(max(0, seq_len - 1))
                n_fallback += 1
        if n_fallback > 0:
            logger.debug(
                "answer_end: %d/%d items fell back to last_answer "
                "(no </answer> tag in completion)", n_fallback, B
            )
        # Surface a warning if fallback rate is high — likely a format issue.
        if n_fallback / max(B, 1) > 0.5:
            logger.warning(
                "answer_end fallback rate is %d/%d (>50%%); model may not "
                "be producing <answer> tags as expected", n_fallback, B
            )
        positions = torch.tensor(positions_list, dtype=torch.long,
                                 device=input_ids.device)
    elif feature_position == "eos":
        eos_id = getattr(processor.tokenizer, "eos_token_id", None)
        if eos_id is None:
            raise RuntimeError("tokenizer has no eos_token_id")
        positions = []
        for b in range(B):
            ids = input_ids[b]
            eos_positions = (ids == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) == 0:
                positions.append(int(attn_mask[b].sum().item()) - 1)
            else:
                positions.append(int(eos_positions[-1].item()))
        positions = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
    else:
        raise ValueError(f"unknown feature_position: {feature_position}")

    # Run forward with hooks.
    with extractor.capture():
        _ = model(**inputs)

    return extractor.gather(
        positions=positions,
        num_heads=cfg.model.expected_num_heads,
        head_dim=cfg.model.expected_head_dim,
    )


# ---------------------------------------------------------------------------
# Self-test on a synthetic toy model — verifies hook plumbing without HF
# ---------------------------------------------------------------------------
def _selftest():
    """Build a toy nn.Module that mimics the path used by AttentionExtractor."""

    class ToyAttn(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x):
            return self.o_proj(x)

    class ToyLayer(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.self_attn = ToyAttn(hidden)

        def forward(self, x):
            return self.self_attn(x)

    class ToyLM(nn.Module):
        def __init__(self, hidden, n_layers):
            super().__init__()
            self.layers = nn.ModuleList([ToyLayer(hidden) for _ in range(n_layers)])

        def forward(self, x):
            for l in self.layers:
                x = l(x)
            return x

    class ToyOuter(nn.Module):
        def __init__(self, hidden, n_layers):
            super().__init__()

            class _LM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.language_model = ToyLM(hidden, n_layers)

                def forward(self, x):
                    return self.language_model(x)
            self.model = _LM()

        def forward(self, x):
            return self.model(x)

    B, T, H, D = 2, 5, 4, 8
    hidden = H * D
    toy = ToyOuter(hidden=hidden, n_layers=3)

    # Sanity 1: locator finds layers
    layers = _get_decoder_layers(toy)
    assert len(layers) == 3

    # Sanity 2: capture and gather
    extractor = AttentionExtractor(toy, layer_indices=[0, 2])
    x = torch.randn(B, T, hidden)
    with extractor.capture():
        _ = toy(x)
    pos = torch.tensor([T - 1, T - 2])
    feats = extractor.gather(pos, num_heads=H, head_dim=D)
    assert feats.tensor.shape == (B, 2, H, D), feats.tensor.shape
    print("model_utils self-test: hook locator + extractor OK", flush=True)

    # Sanity 3: out-of-bounds positions raise
    bad_pos = torch.tensor([T, T + 1])
    with extractor.capture():
        _ = toy(x)
    try:
        extractor.gather(bad_pos, num_heads=H, head_dim=D)
        raise AssertionError("should have raised on OOB position")
    except ValueError:
        pass
    print("model_utils self-test: OOB position rejected OK", flush=True)

    # Sanity 4: hidden mismatch raises
    with extractor.capture():
        _ = toy(x)
    try:
        extractor.gather(torch.tensor([0, 0]), num_heads=H + 1, head_dim=D)
        raise AssertionError("should have raised on hidden mismatch")
    except ValueError:
        pass
    print("model_utils self-test: hidden mismatch rejected OK", flush=True)

    # Sanity 5: gather without capture raises
    e2 = AttentionExtractor(toy)
    try:
        e2.gather(torch.zeros(1, dtype=torch.long), num_heads=H, head_dim=D)
        raise AssertionError("should have raised on uncaptured")
    except RuntimeError:
        pass
    print("model_utils self-test: uncaptured-gather rejected OK", flush=True)

    # Sanity 6: hooks remove on context exit (no leaks across runs)
    extractor2 = AttentionExtractor(toy, layer_indices=[1])
    with extractor2.capture():
        _ = toy(x)
    assert len(extractor2._handles) == 0, "handles not cleaned up"
    print("model_utils self-test: hooks cleaned up OK", flush=True)


if __name__ == "__main__":
    _selftest()
