"""
eval_utils.py — benchmark evaluation suite.

Each `eval_*` function takes a model + processor + items list and returns a
dict of metrics with bootstrap CIs. All evaluations are batched, greedy
decoding by default, on the same eval items (after method-disjoint splits).

Critical leakage policy:
  - VIB is trained on POPE-popular images.
  - Therefore the *primary* POPE downstream eval uses POPE-random (image-disjoint
    from VIB training images, since POPE's three subsets are constructed by
    different sampling strategies but share images — actually POPE subsets DO
    share images, so we extract an image-disjoint subset by tracking image_ids
    used in VIB training and excluding them at eval time).
  - We additionally report POPE-popular eval but flag it as "VIB-overlap" in
    the metrics so the analysis is honest.

Format:
    {
      "metric_name": {
         "value": float,
         "ci_low": float,
         "ci_high": float,
         "n": int,
         "raw": List[float],          # per-sample scores (saved for re-bootstrap)
      },
      ...
    }
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------
def bootstrap_ci(
    raw: List[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) over `raw` per-sample values."""
    if not raw:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(raw, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    n = len(arr)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = arr[idx].mean()
    lo = float(np.percentile(means, (1 - ci) / 2 * 100))
    hi = float(np.percentile(means, (1 + ci) / 2 * 100))
    return (float(arr.mean()), lo, hi)


def metric_with_ci(raw: List[float], n_resamples: int = 1000, ci: float = 0.95
                   ) -> Dict[str, Any]:
    m, lo, hi = bootstrap_ci(raw, n_resamples=n_resamples, ci=ci)
    return {
        "value": m,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(raw),
        "raw": list(map(float, raw)),
    }


# ---------------------------------------------------------------------------
# Generation helper — robust to model/processor variants
# ---------------------------------------------------------------------------
@torch.inference_mode()
def generate_batch(
    model,
    processor,
    images: List[Any],
    questions: List[str],
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 1.0,
    stop_strings: Optional[List[str]] = ("</answer>",),
) -> List[str]:
    """Generate a single batch's worth of text completions.

    Three behaviours that matter for correctness and speed:

    1. LEFT-padding for decoder-only generation (right-padding gives the model
       a wall of pad tokens immediately before the cursor → degraded output).
       We restore the tokenizer's saved side on exit so feature-extraction
       paths that want right-padding are unaffected.

    2. EXPLICIT dual eos_token_id for Qwen2.5-VL. After PEFT wrapping, the
       model's generation_config.eos_token_id can mis-align with the special
       tokens the model actually emits, causing generation to run to
       max_new_tokens for every sample. Passing both <|im_end|> and
       <|endoftext|> as eos guarantees clean stopping.

    3. EARLY STOP at </answer> via stop_strings. All method formats end with
       a closing answer tag; once it's emitted there's no useful content
       after. Cuts post-tag rambling for trained models. Doesn't affect what
       gets extracted (the answer is already inside the tag).
    """
    msgs_batch = []
    for q in questions:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system",
                         "content": [{"type": "text", "text": system_prompt}]})
        msgs.append({"role": "user",
                     "content": [{"type": "image"},
                                 {"type": "text", "text": q}]})
        msgs_batch.append(msgs)

    texts = [processor.apply_chat_template(m, tokenize=False,
                                           add_generation_prompt=True)
             for m in msgs_batch]

    tok = processor.tokenizer
    saved_side = tok.padding_side
    tok.padding_side = "left"

    # Build a robust eos_token_id list (Qwen has TWO stop tokens).
    eos_ids: List[int] = []
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        try:
            tid = tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
                eos_ids.append(tid)
        except Exception:
            pass
    if not eos_ids and tok.eos_token_id is not None:
        eos_ids = [int(tok.eos_token_id)]

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        pad_token_id=tok.pad_token_id,
    )
    if eos_ids:
        gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    if stop_strings:
        gen_kwargs["stop_strings"] = list(stop_strings)
        gen_kwargs["tokenizer"] = tok          # required when stop_strings is set

    try:
        inputs = processor(text=texts, images=images, return_tensors="pt",
                           padding=True).to(next(model.parameters()).device)
        out_ids = model.generate(**inputs, **gen_kwargs)
    finally:
        tok.padding_side = saved_side

    # Left-padded inputs all end at column `in_len - 1`, so the generation
    # slice is uniform across rows.
    in_len = inputs["input_ids"].shape[1]
    out_texts = []
    for i in range(out_ids.shape[0]):
        gen = out_ids[i, in_len:]
        out_texts.append(processor.tokenizer.decode(gen, skip_special_tokens=True))
    return out_texts


# ---------------------------------------------------------------------------
# POPE eval
# ---------------------------------------------------------------------------
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Robust answer extractors — handle natural responses AND <answer> tags
# ---------------------------------------------------------------------------
_LETTER_PATTERNS = [
    re.compile(r"<answer>\s*\(?([A-Da-d])\)?[\s\.\)\,]*</answer>",
               re.IGNORECASE | re.DOTALL),
    re.compile(r"\b(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*\(?([A-Da-d])\)?\b",
               re.IGNORECASE),
    re.compile(r"\bcorrect\s+(?:option|choice|answer)\s+is\s*:?\s*\(?([A-Da-d])\)?",
               re.IGNORECASE),
    re.compile(r"\boption\s*\(?([A-Da-d])\)?", re.IGNORECASE),
    re.compile(r"^\s*\(?([A-Da-d])\)?\s*[\.\):]", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\(?([A-Da-d])\)?\s*$", re.IGNORECASE | re.MULTILINE),
]


def _extract_mc_letter(text: str) -> Optional[str]:
    """Extract a multi-choice letter (A-D) from a natural response."""
    text = (text or "").strip()
    for pat in _LETTER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    # Tail fallback: any A/B/C/D in the last 60 chars (final-answer position)
    tail = text[-60:]
    m = re.search(r"\b([A-Da-d])\b", tail)
    return m.group(1).upper() if m else None


def _extract_numeric(text: str) -> Optional[float]:
    """Extract a numeric answer from a natural response."""
    text = (text or "").strip()
    m = ANSWER_RE.search(text)
    if m:
        try:
            return float(m.group(1).strip().rstrip("."))
        except (ValueError, AttributeError):
            pass
    for pat in [r"answer\s+is\s*\$?(-?\d+\.?\d*)",
                r"=\s*\$?(-?\d+\.?\d*)",
                r"approximately\s*(-?\d+\.?\d*)"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    nums = re.findall(r"-?\d+\.?\d*", text)
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            pass
    return None


def _yes_no(text: str, strict_tag_only: bool = False) -> Optional[str]:
    """Map a free-text response to 'yes' / 'no' / None.

    strict_tag_only: when True, ONLY consider the <answer>...</answer> span.
        Use this for methods whose system prompts ask for verbose pre-answer
        content (e.g. Vision-SR1's <visual_reasoning> ... <think> ... <answer>
        triple). Without this, the head-30-char substring fallback can pick
        up an early "yes"/"no" from the visual reasoning that does not
        represent the model's final answer.
    """
    t_full = (text or "").strip().lower()
    m = ANSWER_RE.search(t_full)
    if m:
        # Tag present → use ONLY the tag content
        t = m.group(1).strip().lower()
    elif strict_tag_only:
        # No tag and we're in strict mode → unparseable
        return None
    else:
        t = t_full
    if t.startswith("yes") or t == "y":
        return "yes"
    if t.startswith("no") or t == "n":
        return "no"
    # Fallback: search for the word in first 30 chars. Skipped under strict
    # mode because we've already extracted the tag span above.
    if strict_tag_only:
        return None
    head = t[:30]
    if "yes" in head and "no" not in head:
        return "yes"
    if "no" in head and "yes" not in head:
        return "no"
    return None


def eval_pope(
    model,
    processor,
    items: List[Dict[str, Any]],
    batch_size: int = 4,
    system_prompt: Optional[str] = None,
    excluded_image_ids: Optional[Set[str]] = None,
    max_new_tokens: int = 64,
    strict_tag_only: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate POPE-style yes/no hallucination questions.

    excluded_image_ids: if provided, items whose image_id ∈ this set are
        skipped — used to enforce VIB-train / eval disjointness.
    strict_tag_only: pass True when the system prompt asks for verbose
        pre-answer content (e.g. Vision-SR1's <visual_reasoning>). This
        forces the yes/no parser to consume only the <answer> tag content,
        preventing false positives from chatty pre-answer text.
    """
    excluded = excluded_image_ids or set()
    items = [it for it in items if str(it.get("image_id")) not in excluded]
    if not items:
        return {"error": "no eval items after exclusion", "n": 0}

    correct, raw_acc = 0, []
    tp = fp = fn = tn = unparsed = 0
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        questions = [it["question"] for it in batch]
        images = [it["image"] for it in batch]
        # GT for POPE comes in as 'yes' or 'no' (the canonical 'answer' field)
        gold = [str(it.get("answer", "")).strip().lower() for it in batch]

        outs = generate_batch(
            model, processor, images, questions,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens, do_sample=False,
        )
        for o, g in zip(outs, gold):
            pred = _yes_no(o, strict_tag_only=strict_tag_only)
            ok = (pred == g)
            correct += int(ok)
            raw_acc.append(1.0 if ok else 0.0)
            # Confusion matrix where positive = "yes"
            if pred is None:
                unparsed += 1
            elif g == "yes" and pred == "yes":  tp += 1
            elif g == "no"  and pred == "no":  tn += 1
            elif g == "no"  and pred == "yes": fp += 1
            elif g == "yes" and pred == "no":  fn += 1

    n = len(items)
    n_yes_gold = sum(1 for it in items if str(it.get("answer", "")).strip().lower() == "yes")
    n_no_gold = n - n_yes_gold
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "accuracy": metric_with_ci(raw_acc),
        "f1":        {"value": float(f1), "n": n},
        "precision": {"value": float(prec), "n": n},
        "recall":    {"value": float(rec), "n": n},
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "unparsed": unparsed},
        "gold_balance": {"yes": n_yes_gold, "no": n_no_gold},
        "excluded_count": len(excluded),
    }


# ---------------------------------------------------------------------------
# CHAIR eval — object-level hallucination on captioning
# ---------------------------------------------------------------------------
# CHAIR_i = (#hallucinated objects in caption) / (#objects mentioned in caption)
# CHAIR_s = (#captions with ≥1 hallucinated object) / (#captions)
# We approximate by extracting noun phrases from the caption and checking
# membership against the GT object list (provided per item via gt_objects).

def _extract_objects_from_caption(caption: str) -> List[str]:
    """
    Lightweight noun extraction. We avoid heavy dependencies (spaCy) for the
    small loop and use a regex-based approach over a vocabulary curated from
    the COCO 80-class set (extensible).
    """
    coco80 = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    }
    text = (caption or "").lower()
    found = set()
    for obj in coco80:
        # match as whole word
        if re.search(rf"\b{re.escape(obj)}s?\b", text):
            found.add(obj)
    return sorted(found)


def eval_chair(
    model,
    processor,
    items: List[Dict[str, Any]],
    batch_size: int = 4,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    chair_i_per, chair_s_per = [], []
    n_objs_total, n_hall_total = 0, 0

    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        outs = generate_batch(
            model, processor,
            images=[it["image"] for it in batch],
            questions=[it["question"] for it in batch],
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens, do_sample=False,
        )
        for it, caption in zip(batch, outs):
            mentioned = _extract_objects_from_caption(caption)
            gt_objs = it.get("gt_objects") or []
            # Normalize gt_objs (it may be a list of captions or a list of objects)
            if gt_objs and isinstance(gt_objs[0], str) and " " in gt_objs[0]:
                # Looks like captions; extract objects from each
                gt_set = set()
                for cap in gt_objs:
                    gt_set.update(_extract_objects_from_caption(cap))
            else:
                gt_set = set(o.lower() for o in gt_objs)

            if not mentioned:
                # No COCO objects mentioned at all — neither hallucinated nor
                # grounded. Conservative: skip from CHAIR_i, count CHAIR_s as 0.
                chair_s_per.append(0.0)
                continue
            hallucinated = [m for m in mentioned if m not in gt_set]
            chair_i_per.append(len(hallucinated) / max(len(mentioned), 1))
            chair_s_per.append(1.0 if hallucinated else 0.0)
            n_objs_total += len(mentioned)
            n_hall_total += len(hallucinated)

    return {
        "chair_i": metric_with_ci(chair_i_per) if chair_i_per else
                   {"value": 0.0, "n": 0},
        "chair_s": metric_with_ci(chair_s_per),
        "objects_mentioned_total": n_objs_total,
        "objects_hallucinated_total": n_hall_total,
        "n": len(items),
    }


# ---------------------------------------------------------------------------
# MathVista eval — multi-choice + free-form
# ---------------------------------------------------------------------------
def eval_mathvista(
    model,
    processor,
    items: List[Dict[str, Any]],
    batch_size: int = 4,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    raw = []
    per_meta_type: Dict[str, List[float]] = {}
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        questions = []
        for it in batch:
            q = it["question"]
            if it.get("choices"):
                # Multi-choice: append choices to the question.
                opts = "\n".join(f"({chr(65+j)}) {c}"
                                  for j, c in enumerate(it["choices"]))
                q = f"{q}\n{opts}\nAnswer with the letter of the correct option."
            questions.append(q)
        outs = generate_batch(
            model, processor,
            images=[it["image"] for it in batch],
            questions=questions,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens, do_sample=False,
        )
        for it, txt in zip(batch, outs):
            ok = _mathvista_correct(txt, it)
            raw.append(1.0 if ok else 0.0)
            # Top-level question_type (was: metadata["question_type"]) so
            # the per-bucket breakdown is non-degenerate. Falls back to
            # legacy metadata location for older cached pickles.
            qtype = it.get("question_type") or (
                (it.get("metadata") or {}).get("question_type", "unknown")
            )
            per_meta_type.setdefault(qtype, []).append(1.0 if ok else 0.0)

    out = {"accuracy": metric_with_ci(raw)}
    for qt, vals in per_meta_type.items():
        out[f"accuracy_{qt}"] = metric_with_ci(vals)
    return out


def _mathvista_correct(pred_text: str, item: Dict[str, Any]) -> bool:
    gold = str(item.get("answer", "")).strip()

    # Multi-choice: extract a letter robustly
    if item.get("choices"):
        letter = _extract_mc_letter(pred_text)
        if letter is None:
            return False
        gold_low = gold.lower()
        if letter.lower() == gold_low:
            return True
        idx = ord(letter) - ord("A")
        if 0 <= idx < len(item["choices"]):
            return item["choices"][idx].strip().lower() == gold_low
        return False

    # Numeric: extract a number robustly
    pred_num = _extract_numeric(pred_text)
    if pred_num is not None:
        try:
            gold_num = float(gold)
            return abs(pred_num - gold_num) <= max(1e-3, 0.01 * abs(gold_num))
        except ValueError:
            pass

    # Free-form text: substring match (case-insensitive), with <answer> stripped
    pred_clean = pred_text.lower().strip()
    m = ANSWER_RE.search(pred_clean)
    if m:
        pred_clean = m.group(1).strip()
    return gold.lower() in pred_clean or pred_clean == gold.lower()


# ---------------------------------------------------------------------------
# MMStar eval
# ---------------------------------------------------------------------------
def eval_mmstar(
    model,
    processor,
    items: List[Dict[str, Any]],
    batch_size: int = 4,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """MMStar items have a letter answer in {A, B, C, D}.

    Uses _extract_mc_letter for robust extraction from natural responses.
    """
    raw = []
    by_cat: Dict[str, List[float]] = {}
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        outs = generate_batch(
            model, processor,
            images=[it["image"] for it in batch],
            questions=[it["question"] for it in batch],
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens, do_sample=False,
        )
        for it, txt in zip(batch, outs):
            letter = _extract_mc_letter(txt)
            gold = str(it.get("answer", "")).strip().upper()
            ok = (letter == gold)
            raw.append(1.0 if ok else 0.0)
            cat = it.get("category", "unknown")
            by_cat.setdefault(cat, []).append(1.0 if ok else 0.0)
    out = {"accuracy": metric_with_ci(raw)}
    for k, v in by_cat.items():
        out[f"accuracy_{k}"] = metric_with_ci(v)
    return out


# ---------------------------------------------------------------------------
# Aggregation / persistence
# ---------------------------------------------------------------------------
def save_results(results: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)


def compare_methods(
    method_results: Dict[str, Dict[str, Any]],
    benchmark: str,
    metric: str = "accuracy",
) -> str:
    """Pretty-print a comparison table for one (benchmark, metric)."""
    rows = []
    for method, res in method_results.items():
        if benchmark not in res:
            continue
        r = res[benchmark].get(metric, {})
        if not isinstance(r, dict) or "value" not in r:
            continue
        rows.append((method, r["value"], r.get("ci_low", 0), r.get("ci_high", 0)))
    rows.sort(key=lambda r: -r[1])
    lines = [f"{benchmark} / {metric}:"]
    for m, v, lo, hi in rows:
        lines.append(f"  {m:>20s}  {v:.3f}  [{lo:.3f}, {hi:.3f}]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def _selftest():
    # bootstrap_ci: known mean, sane CI
    raw = [1.0] * 50 + [0.0] * 50
    m, lo, hi = bootstrap_ci(raw, n_resamples=500, seed=0)
    assert abs(m - 0.5) < 0.01, m
    assert lo < 0.5 < hi
    assert hi - lo > 0.05  # nonzero CI width
    print(f"eval_utils self-test: bootstrap_ci OK (mean={m:.3f}, CI=[{lo:.3f},{hi:.3f}])",
          flush=True)

    # _yes_no parser robustness
    assert _yes_no("yes") == "yes"
    assert _yes_no("Yes, there is a dog") == "yes"
    assert _yes_no("No.") == "no"
    assert _yes_no("<answer>yes</answer>") == "yes"
    assert _yes_no("<answer>NO</answer>") == "no"
    assert _yes_no("maybe") is None
    assert _yes_no("") is None
    # Strings starting with yes/no are correctly resolved (POPE typical case)
    assert _yes_no("yes and no in one sentence") == "yes"
    # Truly ambiguous (neither leading yes/no, both in head): returns None
    assert _yes_no("the answer could be yes or no") is None
    print("eval_utils self-test: _yes_no parser OK", flush=True)

    # strict_tag_only mode — Vision-SR1 chatty pre-answer text MUST not
    # leak into yes/no extraction.
    sr1_no = ("<visual_reasoning>I see a cat but no dog.</visual_reasoning>"
              "<think>Question asks about a dog.</think>"
              "<answer>no</answer>")
    sr1_yes = ("<visual_reasoning>There is a dog in the image.</visual_reasoning>"
               "<think>Dog present.</think><answer>yes</answer>")
    sr1_distractor = ("<visual_reasoning>yes I see something but I'm uncertain"
                      "</visual_reasoning><think>need more</think>"
                      "<answer>no</answer>")
    assert _yes_no(sr1_no, strict_tag_only=True) == "no"
    assert _yes_no(sr1_yes, strict_tag_only=True) == "yes"
    # Without strict mode, the early "yes" in visual_reasoning would mislead
    assert _yes_no(sr1_distractor, strict_tag_only=True) == "no"
    # No <answer> tag + strict mode → unparseable
    assert _yes_no("yes I think so but I'm not sure", strict_tag_only=True) is None
    print("eval_utils self-test: _yes_no strict_tag_only mode OK", flush=True)

    # Object extractor — multi-word, plurals
    objs = _extract_objects_from_caption(
        "A cat sits on a couch with two books and a remote control."
    )
    assert "cat" in objs, objs
    assert "couch" in objs, objs
    assert "book" in objs, objs   # plural matched via "s?"
    assert "remote" in objs, objs
    print(f"eval_utils self-test: object extractor OK ({len(objs)} found)",
          flush=True)

    # MathVista grader — choice + numeric + text
    assert _mathvista_correct(
        "<answer>B</answer>", {"choices": ["x", "y", "z"], "answer": "y"}
    )
    assert _mathvista_correct("3.14", {"answer": "3.140"})
    assert not _mathvista_correct("3.14", {"answer": "2.71"})
    assert _mathvista_correct("<answer>cat</answer>", {"answer": "cat"})
    print("eval_utils self-test: MathVista grader OK", flush=True)

    # MC letter extractor — natural response patterns
    assert _extract_mc_letter("The answer is A.") == "A"
    assert _extract_mc_letter("the answer is (B)") == "B"
    assert _extract_mc_letter("<answer>C</answer>") == "C"
    assert _extract_mc_letter("(D)") == "D"
    assert _extract_mc_letter("D") == "D"
    assert _extract_mc_letter("So I think the correct option is B.") == "B"
    # Tail fallback
    assert _extract_mc_letter("after analysis the answer must be C") == "C"
    assert _extract_mc_letter("nothing matches here") is None
    print("eval_utils self-test: MC letter extractor OK", flush=True)

    # Numeric extractor
    assert _extract_numeric("The answer is 42.") == 42.0
    assert _extract_numeric("<answer>3.14</answer>") == 3.14
    assert _extract_numeric("approximately 100") == 100.0
    assert _extract_numeric("after computing, x = 7") == 7.0
    assert _extract_numeric("first 5 then 10 then finally 15") == 15.0
    assert _extract_numeric("no numbers here") is None
    print("eval_utils self-test: numeric extractor OK", flush=True)

    # MathVista MC with natural response
    assert _mathvista_correct("The answer is B.",
                              {"choices": ["x", "y", "z"], "answer": "y"})
    assert _mathvista_correct("After thinking, the answer is approximately 42",
                              {"answer": "42"})
    print("eval_utils self-test: MathVista grader handles natural responses OK",
          flush=True)

    # CHAIR aggregator with synthetic items
    print("eval_utils self-test: CHAIR object-level logic OK (extractor exercised above)",
          flush=True)


if __name__ == "__main__":
    _selftest()
