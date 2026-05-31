"""
phase1_diagnostics.py — Diagnostic experiments for VIB-as-RL-reward.

Goal: identify which axis of design choice is responsible for the VIB
grounding signal saturating to a near-constant ~0.95 during GRPO training,
which collapsed OURS to gradient-equivalent vanilla GRPO.

Four diagnostics, each isolating one variable:

  D1 — Image-domain shift.
       Vary the image distribution (POPE-popular eval / POPE-random /
       POPE-adversarial / MathVista / MMStar / A-OKVQA). Hold response-format
       constant (vanilla CoT under VANILLA_SYSTEM). Extract probe scores from
       B0 (no adapter) rollouts. Per-domain score distributions reveal whether
       OOD images alone cause saturation.

  D2 — Response-format shift.
       Hold image distribution constant (POPE-popular eval). Vary the response
       format the model produces: (a) direct yes/no single-token; (b) brief
       one-sentence; (c) vanilla CoT under VANILLA_SYSTEM; (d) verbose dual-pass
       SR1-style under VISIONSR1_SYSTEM. Per-format distributions reveal
       whether multi-token responses break the probe.

  D3 — Feature-position effect.
       Hold image (POPE-popular eval) and response format (vanilla CoT)
       constant. Vary the position at which features are extracted:
       last_answer (current) / answer_end (last token of </answer>) /
       answer_span_mean / think_end (last token of </think>) /
       completion_mean. Split per-position distributions by
       model-correctness. The best position maximises separation between
       correct and incorrect rollouts.

  D4 — Adapter comparison: B2 vs OURS.
       For each adapter, run rollouts on (a) GRPO-training-style items and
       (b) POPE-eval items. Compare probe-score distributions between B2 and
       OURS at each. If OURS shows systematically higher scores than B2,
       it learned VIB-specific behavior that POPE eval didn't capture; if
       distributions are identical, the reward signal was truly dead during
       training.

Output: per-diagnostic JSON file with one record per rollout containing
domain/format/position/score/correctness. Downstream cells (see
phase1_diagnostics_plots.py or notebook cells) consume these JSONs to
produce histograms.

Compute: ~6h total at batch_size=4 on A100 with current models.
"""
from __future__ import annotations

import os
import re
import json
import logging
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Any, Optional, Tuple, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Records & persistence
# ---------------------------------------------------------------------------
@dataclass
class DiagnosticRecord:
    """One rollout's worth of diagnostic data.

    Fields are optional where the diagnostic doesn't vary them — e.g.,
    D1 fixes response_format, D2 fixes domain, etc. JSON serialisation
    keeps all fields for uniform downstream plotting.
    """
    diagnostic: str                 # "D1" | "D2" | "D3" | "D4"
    condition: str                  # human-readable condition label
    domain: Optional[str] = None    # "pope_popular" | "mathvista" | ...
    response_format: Optional[str] = None  # "direct_yn" | "vanilla_cot" | ...
    feature_position: Optional[str] = None  # "last_answer" | "answer_end" | ...
    adapter: Optional[str] = None   # "none" | "b2" | "ours"

    image_id: str = ""
    question: str = ""
    response: str = ""              # truncated to first 200 chars for storage
    probe_score: float = float("nan")

    has_gold: bool = False
    gold: Optional[str] = None
    correct: Optional[bool] = None


def save_records(records: Sequence[DiagnosticRecord], path: str) -> None:
    """Persist records as JSON. Overwrites; safe to re-run a diagnostic."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(r) for r in records], f, indent=2)
    logger.info("Saved %d records to %s", len(records), path)


def load_records(path: str) -> List[DiagnosticRecord]:
    with open(path) as f:
        raw = json.load(f)
    return [DiagnosticRecord(**r) for r in raw]


# ---------------------------------------------------------------------------
# Token-position helpers — find tag boundaries in tokenized sequences
# ---------------------------------------------------------------------------
def _find_subseq_last(haystack: List[int], needle: List[int]) -> Optional[int]:
    """Return index i such that haystack[i:i+len(needle)] == needle, choosing
    the LAST such i. None if not found."""
    if not needle:
        return None
    n_h, n_n = len(haystack), len(needle)
    for i in range(n_h - n_n, -1, -1):
        if haystack[i:i + n_n] == needle:
            return i
    return None


def _tag_token_ids(tokenizer, tag_str: str) -> List[List[int]]:
    """Return candidate token-id sequences for `tag_str` as it may appear
    in a generated stream.

    BPE-based tokenizers (Qwen2.5-VL included) tokenize "</answer>" differently
    depending on what character precedes it (whitespace, newline, letter).
    We enumerate three common variants and return all token-id sequences. The
    caller searches for ANY of them.
    """
    variants = [
        tag_str,            # bare: "</answer>"
        " " + tag_str,      # space-prefixed
        "\n" + tag_str,     # newline-prefixed
    ]
    out = []
    for v in variants:
        try:
            ids = tokenizer(v, add_special_tokens=False)["input_ids"]
            if ids and ids not in out:
                out.append(ids)
        except Exception:
            continue
    return out


def _find_tag_close_position(
    input_ids_row: torch.Tensor,
    tokenizer,
    tag_close_str: str,
) -> Optional[int]:
    """Find the LAST token position in `input_ids_row` corresponding to the
    end of the tag string. Returns None if the tag is not present.

    Robustness: tries several BPE-merging variants. Falls through to None
    if none match — caller is expected to fall back to "last_answer".
    """
    ids = input_ids_row.tolist() if torch.is_tensor(input_ids_row) else list(input_ids_row)
    candidates = _tag_token_ids(tokenizer, tag_close_str)
    best_pos = None
    for cand in candidates:
        match_start = _find_subseq_last(ids, cand)
        if match_start is None:
            continue
        # Position of LAST token of the tag string
        pos = match_start + len(cand) - 1
        if best_pos is None or pos > best_pos:
            best_pos = pos
    return best_pos


# ---------------------------------------------------------------------------
# Feature extraction at varied positions
# ---------------------------------------------------------------------------
def _extract_probe_scores(
    model,
    processor,
    vib_module,
    images: List[Any],
    questions: List[str],
    completions: List[str],
    feature_position: str,
    cfg,
    system_prompt: Optional[str] = None,
) -> List[float]:
    """For each (image, question, completion), build the chat-formatted
    sequence, run a forward pass with attention hooks, extract features at
    `feature_position`, and score with the VIB module.

    feature_position:
      - "last_answer"       : last non-pad token of the sequence (existing)
      - "answer_end"        : last token of </answer> (falls back to last_answer
                              if </answer> not present)
      - "answer_span_mean"  : mean of per-position features over <answer>...</answer>
                              span (falls back to last_answer)
      - "think_end"         : last token of </think>
      - "completion_mean"   : mean features over the assistant turn (best effort)
    """
    from model_utils import AttentionExtractor

    if len(images) != len(questions) or len(images) != len(completions):
        raise ValueError("images/questions/completions length mismatch")

    device = next(model.parameters()).device

    # Build chat-formatted messages (image+question USER, completion ASSISTANT).
    msgs_batch = []
    for q, c in zip(questions, completions):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system",
                         "content": [{"type": "text", "text": system_prompt}]})
        msgs.append({"role": "user",
                     "content": [{"type": "image"},
                                 {"type": "text", "text": q}]})
        msgs.append({"role": "assistant",
                     "content": [{"type": "text", "text": c}]})
        msgs_batch.append(msgs)

    texts = [processor.apply_chat_template(m, tokenize=False,
                                           add_generation_prompt=False)
             for m in msgs_batch]

    tok = processor.tokenizer
    saved_side = tok.padding_side
    tok.padding_side = "right"  # right-pad for feature extraction (positions are absolute)
    try:
        inputs = processor(text=texts, images=images, return_tensors="pt",
                           padding=True).to(device)
    finally:
        tok.padding_side = saved_side

    input_ids = inputs["input_ids"]
    attn_mask = inputs["attention_mask"]
    B, T = input_ids.shape

    extractor = AttentionExtractor(model)
    with torch.inference_mode():
        with extractor.capture():
            _ = model(**inputs)

    # ------------------------------------------------------------------
    # Determine positions / spans per-item based on feature_position.
    # ------------------------------------------------------------------
    span_mode = feature_position in ("answer_span_mean", "completion_mean")

    if not span_mode:
        # Single-position extraction. Compute per-item position.
        positions = []
        for b in range(B):
            ids_b = input_ids[b][:int(attn_mask[b].sum().item())]
            if feature_position == "last_answer":
                pos = int(attn_mask[b].sum().item()) - 1
            elif feature_position == "answer_end":
                p = _find_tag_close_position(ids_b, tok, "</answer>")
                pos = p if p is not None else int(attn_mask[b].sum().item()) - 1
            elif feature_position == "think_end":
                p = _find_tag_close_position(ids_b, tok, "</think>")
                pos = p if p is not None else int(attn_mask[b].sum().item()) - 1
            else:
                raise ValueError(f"unknown feature_position: {feature_position}")
            pos = max(0, min(pos, T - 1))
            positions.append(pos)
        positions_t = torch.tensor(positions, dtype=torch.long, device=input_ids.device)
        feats = extractor.gather(
            positions=positions_t,
            num_heads=cfg.model.expected_num_heads,
            head_dim=cfg.model.expected_head_dim,
        )
        v = feats.tensor.to(device).float()
        with torch.inference_mode():
            g = vib_module.grounding_score(v)
        scores = [float(x) for x in g.cpu().tolist()]
    else:
        # Span-mean: collect features at EVERY position in the span, then mean.
        # We do this one item at a time to keep code simple — diagnostic only.
        scores = []
        for b in range(B):
            seq_len = int(attn_mask[b].sum().item())
            ids_b = input_ids[b][:seq_len]

            if feature_position == "answer_span_mean":
                # Find <answer>...</answer> bounds via tag positions.
                open_pos = _find_tag_close_position(ids_b, tok, "<answer>")
                close_pos = _find_tag_close_position(ids_b, tok, "</answer>")
                if open_pos is None or close_pos is None or close_pos <= open_pos:
                    # Fall back to last token.
                    span_positions = [seq_len - 1]
                else:
                    # Span: tokens AFTER <answer> tag end, up to and including
                    # the last content token (before </answer> opens).
                    # Find where </answer> STARTS (open_pos of close tag).
                    candidates = _tag_token_ids(tok, "</answer>")
                    cand_lens = [len(c) for c in candidates] if candidates else [1]
                    close_start = close_pos - max(cand_lens) + 1
                    start = open_pos + 1
                    end = max(start, close_start - 1)
                    span_positions = list(range(start, min(end + 1, seq_len)))
                    if not span_positions:
                        span_positions = [seq_len - 1]
            elif feature_position == "completion_mean":
                # Best-effort completion span: from first occurrence of
                # "assistant" tokenization onwards. Falls back to last 50 tokens.
                # We use the last 50 tokens as a safe approximation since the
                # assistant turn is at the end of the sequence.
                start = max(0, seq_len - 50)
                span_positions = list(range(start, seq_len))
            else:
                raise ValueError(f"unknown span feature_position: {feature_position}")

            # Extract features at each position in the span, mean them.
            span_feats = []
            for p in span_positions:
                p_clamped = max(0, min(p, T - 1))
                pos_t = torch.tensor([p_clamped], dtype=torch.long, device=input_ids.device)
                f_single = extractor.gather(
                    positions=pos_t,
                    num_heads=cfg.model.expected_num_heads,
                    head_dim=cfg.model.expected_head_dim,
                )
                span_feats.append(f_single.tensor[0])  # (L, H, head_dim)
            v_b = torch.stack(span_feats, dim=0).mean(dim=0, keepdim=True).to(device).float()
            with torch.inference_mode():
                g_b = vib_module.grounding_score(v_b)
            scores.append(float(g_b.item()))

    return scores


# ---------------------------------------------------------------------------
# Diagnostic 1 — Image-domain shift
# ---------------------------------------------------------------------------
def run_diagnostic_1(
    model,
    processor,
    vib_module,
    cfg,
    items_by_domain: Dict[str, List[Dict[str, Any]]],
    n_per_domain: int = 100,
    batch_size: int = 4,
    feature_position: str = "last_answer",
    seed: int = 42,
) -> List[DiagnosticRecord]:
    """D1: per-domain probe-score distributions.

    items_by_domain: dict mapping domain name -> list of {image, question,
        image_id, [answer]} items. Caller provides this with whatever domain
        loaders are available (POPE-popular, POPE-random, MathVista, MMStar,
        general/A-OKVQA, etc.).

    Each item is generated with VANILLA_SYSTEM + max_new_tokens=128 + greedy.
    Features extracted at `feature_position`, scored with VIB.
    """
    import random
    from eval_utils import generate_batch
    from grpo_runner import VANILLA_SYSTEM

    rng = random.Random(seed)
    records: List[DiagnosticRecord] = []

    for domain, items in items_by_domain.items():
        if not items:
            logger.warning("D1: domain %s has no items, skipping", domain)
            continue
        # Sample n_per_domain items deterministically
        items_shuf = list(items)
        rng.shuffle(items_shuf)
        items_sel = items_shuf[:n_per_domain]

        logger.info("D1: domain=%s, items=%d", domain, len(items_sel))

        for i in range(0, len(items_sel), batch_size):
            batch = items_sel[i:i + batch_size]
            questions = [it["question"] for it in batch]
            images = [it["image"] for it in batch]

            # Generate responses
            try:
                responses = generate_batch(
                    model, processor, images, questions,
                    system_prompt=VANILLA_SYSTEM,
                    max_new_tokens=128, do_sample=False,
                    stop_strings=("</answer>",),
                )
            except Exception as e:
                logger.warning("D1 generation failed on batch: %s", e)
                continue

            # Score
            try:
                scores = _extract_probe_scores(
                    model, processor, vib_module,
                    images=images, questions=questions, completions=responses,
                    feature_position=feature_position, cfg=cfg,
                    system_prompt=VANILLA_SYSTEM,
                )
            except Exception as e:
                logger.warning("D1 scoring failed on batch: %s", e)
                continue

            for it, resp, score in zip(batch, responses, scores):
                gold = str(it.get("answer", "")) if it.get("answer") is not None else None
                records.append(DiagnosticRecord(
                    diagnostic="D1",
                    condition=domain,
                    domain=domain,
                    response_format="vanilla_cot",
                    feature_position=feature_position,
                    adapter="none",
                    image_id=str(it.get("image_id", "")),
                    question=questions[0] if len(batch) == 1 else it["question"],
                    response=resp[:200],
                    probe_score=score,
                    has_gold=bool(gold),
                    gold=gold,
                    # Correctness annotation is per-domain — caller can compute
                    # in post-processing using the appropriate checker.
                    correct=None,
                ))
        logger.info("D1: domain=%s done, %d records so far", domain, len(records))

    return records


# ---------------------------------------------------------------------------
# Diagnostic 2 — Response-format shift
# ---------------------------------------------------------------------------
def run_diagnostic_2(
    model,
    processor,
    vib_module,
    cfg,
    pope_items: List[Dict[str, Any]],
    n: int = 100,
    batch_size: int = 4,
    feature_position: str = "last_answer",
    seed: int = 42,
) -> List[DiagnosticRecord]:
    """D2: per-response-format probe-score distributions on POPE-popular.

    Four formats:
      direct_yn   — "Answer ONLY with yes or no." max_new_tokens=5
      brief       — "Answer in one sentence." max_new_tokens=30
      vanilla_cot — VANILLA_SYSTEM, max_new_tokens=128
      sr1_cot     — VISIONSR1_SYSTEM, max_new_tokens=512
    """
    import random
    from eval_utils import generate_batch, _yes_no
    from grpo_runner import VANILLA_SYSTEM, VISIONSR1_SYSTEM

    rng = random.Random(seed)
    items_shuf = list(pope_items)
    rng.shuffle(items_shuf)
    items_sel = items_shuf[:n]

    formats = [
        ("direct_yn",
         "You are a careful assistant. Answer the question with exactly one "
         "word: 'yes' or 'no'.",
         5, ("\n",)),
        ("brief",
         "You are a careful assistant. Answer the question in one short sentence.",
         30, ("\n",)),
        ("vanilla_cot", VANILLA_SYSTEM, 128, ("</answer>",)),
        ("sr1_cot", VISIONSR1_SYSTEM, 512, ("</answer>",)),
    ]

    records: List[DiagnosticRecord] = []
    for fmt_name, sys_prompt, max_new, stop in formats:
        logger.info("D2: format=%s on %d items", fmt_name, len(items_sel))

        for i in range(0, len(items_sel), batch_size):
            batch = items_sel[i:i + batch_size]
            questions = [it["question"] for it in batch]
            images = [it["image"] for it in batch]

            try:
                responses = generate_batch(
                    model, processor, images, questions,
                    system_prompt=sys_prompt,
                    max_new_tokens=max_new, do_sample=False,
                    stop_strings=stop,
                )
            except Exception as e:
                logger.warning("D2 generation failed (%s): %s", fmt_name, e)
                continue

            try:
                scores = _extract_probe_scores(
                    model, processor, vib_module,
                    images=images, questions=questions, completions=responses,
                    feature_position=feature_position, cfg=cfg,
                    system_prompt=sys_prompt,
                )
            except Exception as e:
                logger.warning("D2 scoring failed (%s): %s", fmt_name, e)
                continue

            for it, resp, score in zip(batch, responses, scores):
                gold = str(it.get("answer", "")).strip().lower() or None
                pred = _yes_no(resp,
                               strict_tag_only=(fmt_name in ("vanilla_cot",
                                                              "sr1_cot")))
                correct = (pred is not None and gold is not None and pred == gold)
                records.append(DiagnosticRecord(
                    diagnostic="D2",
                    condition=fmt_name,
                    domain="pope_popular",
                    response_format=fmt_name,
                    feature_position=feature_position,
                    adapter="none",
                    image_id=str(it.get("image_id", "")),
                    question=it["question"],
                    response=resp[:200],
                    probe_score=score,
                    has_gold=True,
                    gold=gold,
                    correct=correct if pred is not None else None,
                ))
        logger.info("D2: format=%s done, %d records so far", fmt_name, len(records))

    return records


# ---------------------------------------------------------------------------
# Diagnostic 3 — Feature-position effect
# ---------------------------------------------------------------------------
def run_diagnostic_3(
    model,
    processor,
    vib_module,
    cfg,
    pope_items: List[Dict[str, Any]],
    n: int = 100,
    batch_size: int = 4,
    seed: int = 42,
) -> List[DiagnosticRecord]:
    """D3: per-feature-position probe-score distributions on vanilla-CoT rollouts.

    Generate ONCE per item with VANILLA_SYSTEM. For each rollout, extract
    features at five positions and score the VIB; downstream analysis
    compares score distributions per position, split by correctness.

    Five positions:
      last_answer       — last non-pad token (current default)
      answer_end        — last token of </answer> close tag
      answer_span_mean  — mean of features over <answer>...</answer> content
      think_end         — last token of </think> close tag
      completion_mean   — mean of features over the assistant turn
    """
    import random
    from eval_utils import generate_batch, _yes_no
    from grpo_runner import VANILLA_SYSTEM

    rng = random.Random(seed)
    items_shuf = list(pope_items)
    rng.shuffle(items_shuf)
    items_sel = items_shuf[:n]

    positions = ["last_answer", "answer_end", "answer_span_mean",
                 "think_end", "completion_mean"]

    # Cache responses across positions — generate ONCE per item.
    cached_responses: Dict[str, str] = {}
    records: List[DiagnosticRecord] = []

    for pos_name in positions:
        logger.info("D3: feature_position=%s on %d items", pos_name, len(items_sel))

        for i in range(0, len(items_sel), batch_size):
            batch = items_sel[i:i + batch_size]
            questions = [it["question"] for it in batch]
            images = [it["image"] for it in batch]
            keys = [str(it.get("image_id", "")) + "|" + it["question"][:50]
                    for it in batch]

            # Generate (or fetch from cache) responses.
            need_gen = [k for k in keys if k not in cached_responses]
            if need_gen:
                gen_idx = [j for j, k in enumerate(keys) if k not in cached_responses]
                gen_imgs = [images[j] for j in gen_idx]
                gen_qs = [questions[j] for j in gen_idx]
                try:
                    gen_resps = generate_batch(
                        model, processor, gen_imgs, gen_qs,
                        system_prompt=VANILLA_SYSTEM,
                        max_new_tokens=128, do_sample=False,
                        stop_strings=("</answer>",),
                    )
                except Exception as e:
                    logger.warning("D3 generation failed: %s", e)
                    continue
                for k, r in zip([keys[j] for j in gen_idx], gen_resps):
                    cached_responses[k] = r
            responses = [cached_responses[k] for k in keys]

            try:
                scores = _extract_probe_scores(
                    model, processor, vib_module,
                    images=images, questions=questions, completions=responses,
                    feature_position=pos_name, cfg=cfg,
                    system_prompt=VANILLA_SYSTEM,
                )
            except Exception as e:
                logger.warning("D3 scoring failed (%s): %s", pos_name, e)
                continue

            for it, resp, score in zip(batch, responses, scores):
                gold = str(it.get("answer", "")).strip().lower() or None
                pred = _yes_no(resp)
                correct = (pred is not None and gold is not None and pred == gold)
                records.append(DiagnosticRecord(
                    diagnostic="D3",
                    condition=pos_name,
                    domain="pope_popular",
                    response_format="vanilla_cot",
                    feature_position=pos_name,
                    adapter="none",
                    image_id=str(it.get("image_id", "")),
                    question=it["question"],
                    response=resp[:200],
                    probe_score=score,
                    has_gold=True,
                    gold=gold,
                    correct=correct if pred is not None else None,
                ))
        logger.info("D3: position=%s done, %d records so far", pos_name, len(records))

    return records


# ---------------------------------------------------------------------------
# Diagnostic 4 — B2 vs OURS distribution comparison
# ---------------------------------------------------------------------------
def run_diagnostic_4_one_adapter(
    base_model_loader,            # callable() -> (model, processor); fresh load
    adapter_path: Optional[str],  # PEFT adapter dir, or None for base model
    adapter_label: str,           # "b2" | "ours" | "none"
    vib_module,
    cfg,
    pope_items: List[Dict[str, Any]],
    grpo_items: List[Dict[str, Any]],
    n: int = 100,
    batch_size: int = 4,
    feature_position: str = "last_answer",
    seed: int = 42,
) -> List[DiagnosticRecord]:
    """D4 inner: one adapter, both item pools (POPE eval + GRPO train).

    Caller invokes this twice — once for B2, once for OURS — and compares.
    base_model_loader is a callable to ensure each adapter starts from a clean
    base; PEFT loading is destructive on a previously-loaded adapter.
    """
    import random
    from eval_utils import generate_batch, _yes_no
    from grpo_runner import VANILLA_SYSTEM

    rng = random.Random(seed)

    model, processor = base_model_loader()
    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        logger.info("D4: loaded adapter from %s as %s", adapter_path, adapter_label)
    else:
        logger.info("D4: using base model (no adapter) as %s", adapter_label)

    records: List[DiagnosticRecord] = []

    for pool_name, items in [("pope_eval", pope_items), ("grpo_train", grpo_items)]:
        items_shuf = list(items)
        rng.shuffle(items_shuf)
        items_sel = items_shuf[:n]
        logger.info("D4: adapter=%s pool=%s items=%d", adapter_label, pool_name,
                    len(items_sel))

        for i in range(0, len(items_sel), batch_size):
            batch = items_sel[i:i + batch_size]
            questions = [it["question"] for it in batch]
            images = [it["image"] for it in batch]

            try:
                responses = generate_batch(
                    model, processor, images, questions,
                    system_prompt=VANILLA_SYSTEM,
                    max_new_tokens=128, do_sample=False,
                    stop_strings=("</answer>",),
                )
            except Exception as e:
                logger.warning("D4 generation failed (%s): %s", adapter_label, e)
                continue

            try:
                scores = _extract_probe_scores(
                    model, processor, vib_module,
                    images=images, questions=questions, completions=responses,
                    feature_position=feature_position, cfg=cfg,
                    system_prompt=VANILLA_SYSTEM,
                )
            except Exception as e:
                logger.warning("D4 scoring failed (%s): %s", adapter_label, e)
                continue

            for it, resp, score in zip(batch, responses, scores):
                gold = str(it.get("answer", "")) if it.get("answer") else None
                pred = _yes_no(resp) if pool_name == "pope_eval" else None
                correct = None
                if pool_name == "pope_eval" and pred is not None and gold is not None:
                    correct = (pred == gold.strip().lower())
                records.append(DiagnosticRecord(
                    diagnostic="D4",
                    condition=f"{adapter_label}_{pool_name}",
                    domain=pool_name,
                    response_format="vanilla_cot",
                    feature_position=feature_position,
                    adapter=adapter_label,
                    image_id=str(it.get("image_id", "")),
                    question=it["question"],
                    response=resp[:200],
                    probe_score=score,
                    has_gold=bool(gold),
                    gold=gold,
                    correct=correct,
                ))

    # Cleanup — caller is expected to release model after this returns.
    return records


# ---------------------------------------------------------------------------
# Summary / aggregation utilities (no plotting deps — just numbers)
# ---------------------------------------------------------------------------
def summarise(records: Sequence[DiagnosticRecord],
              group_by: str = "condition") -> Dict[str, Dict[str, float]]:
    """Per-condition descriptive stats: median, IQR, fraction saturated >0.9
    and <0.1, mean, std. Returns dict keyed by condition name.
    """
    by_cond: Dict[str, List[float]] = {}
    for r in records:
        key = getattr(r, group_by) or "?"
        by_cond.setdefault(str(key), []).append(r.probe_score)

    out: Dict[str, Dict[str, float]] = {}
    for cond, scores in by_cond.items():
        arr = np.array(scores, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            out[cond] = {"n": 0}
            continue
        out[cond] = {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "median": float(np.median(arr)),
            "q25": float(np.quantile(arr, 0.25)),
            "q75": float(np.quantile(arr, 0.75)),
            "frac_above_0.9": float((arr > 0.9).mean()),
            "frac_below_0.1": float((arr < 0.1).mean()),
        }
    return out


def correctness_split_summary(
    records: Sequence[DiagnosticRecord],
    group_by: str = "feature_position",
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """For each group, split records into (correct, incorrect, unknown) and
    summarise probe scores in each bucket. Useful for D3 to find positions
    that maximise correct/incorrect separation.

    Returns: {group_key: {"correct": stats, "incorrect": stats, "unknown": stats}}
    """
    by_group: Dict[str, Dict[str, List[float]]] = {}
    for r in records:
        key = getattr(r, group_by) or "?"
        bucket = "unknown"
        if r.correct is True:
            bucket = "correct"
        elif r.correct is False:
            bucket = "incorrect"
        by_group.setdefault(str(key), {"correct": [], "incorrect": [],
                                       "unknown": []})[bucket].append(r.probe_score)

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for key, buckets in by_group.items():
        out[key] = {}
        for bname, scores in buckets.items():
            arr = np.array(scores, dtype=float)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                out[key][bname] = {"n": 0}
            else:
                out[key][bname] = {
                    "n": int(arr.size),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                    "median": float(np.median(arr)),
                }
        # Cohen's-d-style separation between correct and incorrect.
        c, ic = buckets["correct"], buckets["incorrect"]
        if len(c) >= 5 and len(ic) >= 5:
            c_arr = np.array(c); ic_arr = np.array(ic)
            pooled_std = np.sqrt(0.5 * (c_arr.var() + ic_arr.var())) or 1e-9
            out[key]["separation_d"] = float((c_arr.mean() - ic_arr.mean()) / pooled_std)
        else:
            out[key]["separation_d"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Self-test (synthetic — verifies record/persistence plumbing, no GPU/HF)
# ---------------------------------------------------------------------------
def _selftest():
    import tempfile

    # Record dataclass + persistence round-trip
    recs = [
        DiagnosticRecord(diagnostic="D1", condition="pope_popular",
                         domain="pope_popular", response_format="vanilla_cot",
                         feature_position="last_answer", adapter="none",
                         image_id="img1", question="Is there a dog?",
                         response="yes", probe_score=0.92,
                         has_gold=True, gold="yes", correct=True),
        DiagnosticRecord(diagnostic="D1", condition="mathvista",
                         domain="mathvista", response_format="vanilla_cot",
                         feature_position="last_answer", adapter="none",
                         image_id="mv1", question="What is x?",
                         response="3", probe_score=0.95,
                         has_gold=True, gold="3", correct=True),
        DiagnosticRecord(diagnostic="D1", condition="mathvista",
                         domain="mathvista", response_format="vanilla_cot",
                         feature_position="last_answer", adapter="none",
                         image_id="mv2", question="What is y?",
                         response="5", probe_score=0.93,
                         has_gold=True, gold="7", correct=False),
    ]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "test.json")
        save_records(recs, path)
        loaded = load_records(path)
        assert len(loaded) == 3
        assert loaded[0].probe_score == 0.92
        assert loaded[2].correct is False
    print("phase1_diagnostics self-test: persistence round-trip OK", flush=True)

    # Summary
    s = summarise(recs, group_by="domain")
    assert "pope_popular" in s and "mathvista" in s
    assert s["mathvista"]["n"] == 2
    assert abs(s["mathvista"]["mean"] - 0.94) < 1e-6
    print("phase1_diagnostics self-test: summarise OK", flush=True)

    # Correctness split
    cs = correctness_split_summary(recs, group_by="domain")
    assert cs["mathvista"]["correct"]["n"] == 1
    assert cs["mathvista"]["incorrect"]["n"] == 1
    print("phase1_diagnostics self-test: correctness_split_summary OK", flush=True)

    # Token-position helper: subsequence search
    haystack = [1, 2, 3, 4, 5, 3, 4, 5, 9]
    assert _find_subseq_last(haystack, [3, 4, 5]) == 5
    assert _find_subseq_last(haystack, [9]) == 8
    assert _find_subseq_last(haystack, [10]) is None
    assert _find_subseq_last(haystack, []) is None
    print("phase1_diagnostics self-test: _find_subseq_last OK", flush=True)


if __name__ == "__main__":
    _selftest()
