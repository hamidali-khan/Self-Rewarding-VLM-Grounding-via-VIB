"""
data_utils.py — dataset construction with image-disjoint splits.

The single most important property of this file is **no image leakage** between
splits. POPE has multiple yes/no questions per image; if two splits share an
image, the VIB validation AUPRC is inflated. We enforce image-disjoint splits
at construction time and assert it at the end of every split function.

Each loader returns a `datasets.Dataset` (or list of dicts when datasets is
unavailable, e.g. in CI). The schema is uniform:

    {
        "image": PIL.Image | dict-from-HF,
        "image_id": str,                       # for split-disjointness
        "question": str,
        "answer": str,                         # ground truth
        "label": Optional[int],                # 1 = hallucination, 0 = grounded (POPE only)
        "split_origin": str,                   # provenance, e.g. "pope.popular"
    }

For GRPO training data, an additional "domain" key is added: math|science|general.
"""
from __future__ import annotations

import os
import io
import json
import random
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Iterable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy imports — datasets and PIL are only needed when loaders are called
# ---------------------------------------------------------------------------
def _lazy_imports():
    try:
        from datasets import load_dataset, Dataset       # type: ignore
        from PIL import Image                             # type: ignore
        return load_dataset, Dataset, Image
    except ImportError as e:
        raise ImportError(
            "data_utils requires `datasets` and `Pillow`. "
            "Install with: pip install datasets Pillow"
        ) from e


# ---------------------------------------------------------------------------
# Image-disjoint splitter
# ---------------------------------------------------------------------------
def image_disjoint_split(
    items: List[Dict[str, Any]],
    train_n: int,
    val_n: int,
    seed: int,
    image_id_key: str = "image_id",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split a list of items so no image appears in both train and val.

    Strategy:
      1. Group items by image_id.
      2. Shuffle the *image_ids* deterministically.
      3. Walk image_ids, accumulating items into train then val until quotas hit.
      4. Assert disjointness before return.

    Raises if quotas cannot be met from the available data.
    """
    if not items:
        raise ValueError("image_disjoint_split: empty items")
    for it in items[:5]:
        if image_id_key not in it:
            raise KeyError(
                f"item missing '{image_id_key}': keys={list(it.keys())[:8]}"
            )

    by_img: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_img.setdefault(str(it[image_id_key]), []).append(it)

    rng = random.Random(seed)
    image_ids = sorted(by_img.keys())   # sort first for determinism across pythons
    rng.shuffle(image_ids)

    train, val = [], []
    train_imgs, val_imgs = set(), set()
    for img_id in image_ids:
        bucket = by_img[img_id]
        if len(train) < train_n:
            train.extend(bucket)
            train_imgs.add(img_id)
        elif len(val) < val_n:
            val.extend(bucket)
            val_imgs.add(img_id)
        else:
            break

    # Trim to exactly train_n / val_n (may overshoot due to bucket sizes).
    train = train[:train_n]
    val = val[:val_n]

    # ---- Critical safety asserts ----
    assert len(train) >= min(train_n, len(items) - val_n), (
        f"insufficient items for train: got {len(train)}, want {train_n}"
    )
    overlap = train_imgs & val_imgs
    assert not overlap, (
        f"IMAGE LEAKAGE: {len(overlap)} images in both splits: {list(overlap)[:5]}"
    )
    train_set = {str(t[image_id_key]) for t in train}
    val_set = {str(v[image_id_key]) for v in val}
    assert not (train_set & val_set), "image leakage at item level"

    logger.info(
        "image_disjoint_split: %d items / %d images train, %d items / %d images val",
        len(train), len(train_set), len(val), len(val_set),
    )
    return train, val


# ---------------------------------------------------------------------------
# POPE loader
# ---------------------------------------------------------------------------
# POPE items: {"image": <PIL>, "question": "Is there a X?", "label": "yes"|"no"}
# Hallucination convention (matching VIB-Probe Appendix B.1):
#   - When ground-truth label is "yes", a "no" answer is the hallucination case
#     and the corresponding response carries label=1 ("hallucinated").
#   - When ground-truth label is "no", a "yes" answer is the hallucination case.
# We construct BOTH responses (yes/no) per question so the VIB has balanced
# positive/negative training data.

POPE_HF_NAME = "lmms-lab/POPE"


def load_pope(
    subset: str = "popular",
    seed: int = 42,
    cap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load POPE items as a flat list. Each base question yields two paired items
    (a hallucinated and a grounded response) to match VIB-Probe's training
    construction.

    subset: "popular" | "random" | "adversarial" | "all"
    cap:    if not None, take first `cap` *base questions* before pairing.

    lmms-lab/POPE schema (verified Nov 2024+):
        config="Full" exposes splits: ["popular", "random", "adversarial"]
        fields: id, question_id, question, answer ("yes"/"no"),
                image_source (image filename), image (PIL), category
    """
    load_dataset, _, _ = _lazy_imports()

    subsets = ["popular", "random", "adversarial"] if subset == "all" else [subset]
    items: List[Dict[str, Any]] = []
    for sub in subsets:
        # POPE's three subsets are *splits* of the "Full" config, not configs.
        ds = load_dataset(POPE_HF_NAME, "Full", split=sub)
        if cap is not None and cap < len(ds):
            # Image-aware capping: take first images, not first rows, to keep
            # multi-question groupings intact. The per-image key is image_source.
            seen, kept = set(), []
            for row in ds:
                key = str(row.get("image_source") or row.get("id")
                          or row.get("question_id") or id(row))
                if key in seen:
                    continue
                kept.append(row)
                seen.add(key)
                if len(kept) >= cap:
                    break
            ds = kept
        for row in ds:
            img_id = str(row.get("image_source") or row.get("id")
                         or row.get("question_id") or id(row))
            # Field name is `answer` ("yes"/"no") on this dataset; older
            # mirrors used `label`. Be defensive.
            raw = row.get("answer", row.get("label", ""))
            gt = str(raw).strip().lower()
            assert gt in ("yes", "no"), (
                f"unexpected POPE answer/label: {gt!r}; row keys={list(row)}"
            )
            for response, hallucinated in (("yes", gt != "yes"),
                                            ("no",  gt != "no")):
                items.append({
                    "image": row["image"],
                    "image_id": img_id,
                    "question": row["question"],
                    "answer": gt,
                    "response": response,
                    "label": int(hallucinated),
                    "split_origin": f"pope.{sub}",
                })
    return items


def build_pope_for_vib(
    cfg,
    exclude_image_ids: Optional[set] = None,
    exclude_items: Optional[set] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build (train, val) lists for VIB training, image-disjoint.

    When cfg.data.vib_pope_subsets has multiple entries, the labeled
    pools from each subset are concatenated before the image-disjoint
    train/val split. This produces a probe robust to question
    construction variation across POPE subsets.

    Image-disjoint split is enforced on the COMBINED pool — no image
    appears in both train and val, regardless of which subset it came
    from. The probe's effective training distribution is the union of
    the requested subsets.

    Two exclusion mechanisms:

    exclude_image_ids: optional set of image_id strings to drop from
        the labeled pool BEFORE the train/val split. Used when working
        with datasets that have abundant unique images (e.g., AMBER).
        Note: POPE has only ~500 unique images shared across all subsets,
        so image-level exclusion against POPE-eval pool will exhaust the
        pool. Use exclude_items for POPE.

    exclude_items: optional set of (image_id, question) tuples to drop
        from the labeled pool. ITEM-level exclusion — keeps items that
        share images with the excluded set but have different questions.
        This is the correct exclusion mechanism for POPE-based pools
        (since POPE's image pool is too small for image-disjoint splits)
        and matches the methodology of the VIB-Probe paper.
    """
    subsets = cfg.data.vib_pope_subsets or [cfg.data.pope_subset]
    if len(subsets) == 1:
        # Identical to the previous single-subset behavior.
        base = load_pope(subset=subsets[0], seed=cfg.data.split_seed)
    else:
        # Concatenate labeled pools from each subset.
        pieces = []
        for sub in subsets:
            piece = load_pope(subset=sub, seed=cfg.data.split_seed)
            for it in piece:
                it["_source_subset"] = sub  # provenance for later inspection
            pieces.append(piece)
            logger.info("VIB pool: subset=%s contributed %d items",
                        sub, len(piece))
        base = [it for piece in pieces for it in piece]
        logger.info("VIB pool: combined %d subsets → %d total items",
                    len(subsets), len(base))

    # Image-level exclusion (for datasets with abundant images).
    if exclude_image_ids:
        n_before = len(base)
        base = [it for it in base
                if str(it.get("image_id", "")) not in exclude_image_ids]
        n_after = len(base)
        logger.info(
            "VIB pool: image-excluded %d items (%d → %d) overlapping with "
            "%d external image_ids",
            n_before - n_after, n_before, n_after, len(exclude_image_ids),
        )
        if n_after < int(0.5 * n_before):
            logger.warning(
                "VIB pool: more than 50%% of items were excluded by "
                "image_ids; this is expected for POPE (small image pool). "
                "Use exclude_items for item-level exclusion instead.",
            )

    # Item-level exclusion (for POPE, which has small image pool).
    if exclude_items:
        n_before = len(base)
        base = [it for it in base
                if (str(it.get("image_id", "")), it.get("question", ""))
                   not in exclude_items]
        n_after = len(base)
        logger.info(
            "VIB pool: item-excluded %d items (%d → %d) matching %d "
            "(image_id, question) tuples",
            n_before - n_after, n_before, n_after, len(exclude_items),
        )

    train, val = image_disjoint_split(
        base,
        train_n=cfg.data.pope_train_n,
        val_n=cfg.data.pope_val_n,
        seed=cfg.data.split_seed,
    )
    return train, val


def load_pope_for_grpo(
    cfg,
    n: int,
    subset: str = "popular",
    exclude_image_ids: Optional[set] = None,
    exclude_items: Optional[set] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load POPE items for use as GRPO training data.

    Phase 2B: replacing the A-OKVQA general subset with POPE items so
    the VIB probe is in-distribution for ~40% of training rollouts.

    subset: which POPE subset to draw GRPO items from. Defaults to
        "popular" for backward compatibility, but Phase 2B v6 onward
        should use "random" or "adversarial" because POPE-eval consumes
        the entire popular subset (3000 items = full pair set), leaving
        no popular items available after item-level exclusion. The
        expanded VIB probe (trained on all three subsets) is in-
        distribution for any choice.

    Two exclusion mechanisms (mirroring build_pope_for_vib):

    exclude_image_ids: image-level exclusion. Drops any item whose
        image_id is in the set. For POPE this typically exhausts
        the pool — use exclude_items instead.

    exclude_items: item-level exclusion. Drops items whose
        (image_id, question) tuple is in the set. Correct mechanism
        for POPE.

    Deduplicates the expanded yes/no pool to one item per
    (image_id, question) pair — without this, each pair would appear
    twice with identical gold answer (one with response="yes" and one
    with response="no"), wasting half the training capacity on
    duplicate gold.

    Returns items in the GRPO row format (image, question, answer,
    image_id, domain).
    """
    rng = random.Random(seed)
    pool = load_pope(subset=subset, seed=cfg.data.split_seed)
    excluded_imgs = exclude_image_ids or set()
    excluded_items = exclude_items or set()

    n_before = len(pool)
    if excluded_imgs:
        pool = [it for it in pool
                if str(it.get("image_id", "")) not in excluded_imgs]
    if excluded_items:
        pool = [it for it in pool
                if (str(it.get("image_id", "")), it.get("question", ""))
                   not in excluded_items]
    n_after = len(pool)
    rng.shuffle(pool)

    out: List[Dict[str, Any]] = []
    seen_pairs: set = set()
    for it in pool:
        if len(out) >= n:
            break
        # Deduplicate at the (image_id, question) level. load_pope returns
        # the expanded yes/no pool (each pair appears twice with different
        # `response` fields); for GRPO we only want one row per logical
        # question since the gold answer is the same in both expansions.
        pair_key = (str(it.get("image_id", "")), it.get("question", ""))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        out.append({
            "image": it["image"],
            "question": it["question"],
            "answer": str(it["answer"]).strip().lower(),
            "image_id": it.get("image_id", ""),
            "domain": "pope_general",
            "split_origin": it.get("split_origin", f"pope.{subset}"),
        })

    if len(out) < int(0.8 * n):
        logger.warning(
            "load_pope_for_grpo(subset=%s): only got %d/%d items after "
            "excluding (%d images, %d items); pool dropped from %d to %d, "
            "then deduplicated to %d unique pairs",
            subset, len(out), n, len(excluded_imgs), len(excluded_items),
            n_before, n_after, len(seen_pairs),
        )
    else:
        logger.info(
            "load_pope_for_grpo(subset=%s): %d items (excluded %d images, "
            "%d items; pool %d → %d; deduplicated to %d unique pairs)",
            subset, len(out), len(excluded_imgs), len(excluded_items),
            n_before, n_after, len(seen_pairs),
        )
    return out


def load_pope_for_eval(
    subset: str = "random",
    n: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load POPE items for DOWNSTREAM EVALUATION (distinct from VIB training).

    Critical differences vs. `load_pope`:
      1. NO dedup-by-image. We want one question per row, preserving POPE's
         natural 50/50 yes/no balance. The cap-path in `load_pope` keeps only
         the first row per image, which for POPE's row ordering ends up
         all-yes — the bug that produced TN=0/FP=0 in mid-report results.
      2. NO response/label expansion. Eval items just need (image, question,
         gold_answer). The (response, hallucinated) pairing in `load_pope` is
         a VIB-training-specific construct.
      3. Random shuffle + cap, NOT first-N-images dedup.

    Returns a list of dicts with schema:
        {image, image_id, question, answer, split_origin}
    Where `answer` is the canonical yes/no ground truth.
    """
    load_dataset, _, _ = _lazy_imports()

    subsets = ["popular", "random", "adversarial"] if subset == "all" else [subset]
    raw_rows: List[Dict[str, Any]] = []
    for sub in subsets:
        ds = load_dataset(POPE_HF_NAME, "Full", split=sub)
        for row in ds:
            img_id = str(row.get("image_source") or row.get("id")
                         or row.get("question_id") or id(row))
            raw = row.get("answer", row.get("label", ""))
            gt = str(raw).strip().lower()
            if gt not in ("yes", "no"):
                continue
            raw_rows.append({
                "image": row["image"],
                "image_id": img_id,
                "question": row["question"],
                "answer": gt,
                "split_origin": f"pope.{sub}",
            })

    # Shuffle deterministically, then cap.
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    if n is not None and n < len(raw_rows):
        raw_rows = raw_rows[:n]

    # Sanity-check yes/no balance for early-warning of dataset issues.
    n_yes = sum(1 for r in raw_rows if r["answer"] == "yes")
    n_no = len(raw_rows) - n_yes
    logger.info(
        "load_pope_for_eval(%s, n=%s): %d items (yes=%d, no=%d, ratio=%.2f)",
        subset, n, len(raw_rows), n_yes, n_no, n_yes / max(len(raw_rows), 1),
    )
    if len(raw_rows) >= 50 and (n_yes == 0 or n_no == 0):
        logger.warning(
            "load_pope_for_eval: yes/no split is %d/%d — eval will be degenerate",
            n_yes, n_no,
        )
    return raw_rows


# ---------------------------------------------------------------------------
# CHAIR / COCO captioning subset
# ---------------------------------------------------------------------------
# CHAIR is a metric, not a dataset — we evaluate it on a COCO-2014-val image
# subset, generate captions, then compare to ground-truth object lists.
# Source dataset: COCO 2014 val annotations (load via HF or pycocotools).

COCO_VAL_HF_NAME = "lmms-lab/COCO-Caption2017"   # convenient HF mirror; falls back


def load_chair_eval_set(
    n: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load a small COCO val subset for CHAIR evaluation."""
    load_dataset, _, _ = _lazy_imports()
    try:
        ds = load_dataset(COCO_VAL_HF_NAME, split="val")
    except Exception as e:
        logger.warning("COCO-Caption2017 not available, trying COCO val 2014: %s", e)
        ds = load_dataset("HuggingFaceM4/COCO", split="validation")

    # Group by image so we don't sample duplicates.
    by_img: Dict[str, Dict[str, Any]] = {}
    for row in ds:
        img_id = str(row.get("image_id", row.get("cocoid", id(row))))
        if img_id in by_img:
            continue
        by_img[img_id] = {
            "image": row["image"],
            "image_id": img_id,
            "question": "Describe the image in detail.",
            "answer": "",            # CHAIR uses object list, not a string answer
            "gt_objects": row.get("answer", row.get("captions", [])),
            "split_origin": "coco.val",
        }

    rng = random.Random(seed)
    image_ids = sorted(by_img.keys())
    rng.shuffle(image_ids)
    return [by_img[i] for i in image_ids[:n]]


# ---------------------------------------------------------------------------
# MathVista loader
# ---------------------------------------------------------------------------
MATHVISTA_HF_NAME = "AI4Math/MathVista"


def load_mathvista(split: str = "testmini", n: Optional[int] = None) -> List[Dict[str, Any]]:
    load_dataset, _, _ = _lazy_imports()
    ds = load_dataset(MATHVISTA_HF_NAME, split=split)
    items = []
    for row in ds:
        # NOTE: MathVista on HF stores question_type/answer_type at row top
        # level, not under metadata. The eval bucket reporting was reading
        # `metadata["question_type"]` and always finding it missing → every
        # item was bucketed as "unknown".
        items.append({
            "image": row["decoded_image"] if "decoded_image" in row else row["image"],
            "image_id": str(row.get("pid", row.get("question_id", id(row)))),
            "question": row["question"],
            "answer": str(row.get("answer", "")),
            "choices": row.get("choices", None),
            "question_type": row.get("question_type", "unknown"),  # text | multi_choice
            "answer_type": row.get("answer_type", "unknown"),      # text|integer|float|list
            "metadata": row.get("metadata", {}),
            "split_origin": f"mathvista.{split}",
        })
    if n is not None:
        items = items[:n]
    return items


# ---------------------------------------------------------------------------
# MMStar loader
# ---------------------------------------------------------------------------
MMSTAR_HF_NAME = "Lin-Chen/MMStar"


def load_mmstar(n: Optional[int] = None, seed: int = 42) -> List[Dict[str, Any]]:
    load_dataset, _, _ = _lazy_imports()
    ds = load_dataset(MMSTAR_HF_NAME, split="val")
    items = []
    for row in ds:
        items.append({
            "image": row["image"],
            "image_id": str(row.get("index", id(row))),
            "question": row["question"],
            "answer": str(row.get("answer", "")),
            "category": row.get("category", ""),
            "split_origin": "mmstar.val",
        })
    if n is not None and n < len(items):
        rng = random.Random(seed)
        items = rng.sample(items, n)
    return items


# ---------------------------------------------------------------------------
# GRPO training mix
# ---------------------------------------------------------------------------
# We assemble the GRPO training data from three domains so the small loop
# exercises the same skill mix the full run will see.
#
# Default sources (all on HF):
#   math    : "lmms-lab/multimodal-open-r1-8k-verified" (verified reasoning)
#   science : "derek-thomas/ScienceQA"
#   general : "HuggingFaceM4/A-OKVQA"
#
# Each can be overridden via env vars to swap in alternatives.

DEFAULT_GRPO_SOURCES = {
    "math":    os.environ.get("GRPO_MATH_HF",    "lmms-lab/multimodal-open-r1-8k-verified"),
    "science": os.environ.get("GRPO_SCIENCE_HF", "derek-thomas/ScienceQA"),
    "general": os.environ.get("GRPO_GENERAL_HF", "HuggingFaceM4/A-OKVQA"),
}


# Regex for parsing <answer>...</answer> from CoT-style text.
_GRPO_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>",
                              re.DOTALL | re.IGNORECASE)


def _grpo_row_out(img, image_id, question, answer, domain) -> Dict[str, Any]:
    """Canonical schema for one GRPO training item.

    `question` may already include appended multi-choice options + an
    "Answer with the letter ..." instruction for MC sources; `answer` is
    the gold string the model must produce inside <answer>...</answer>
    (a single letter A-D for MC items; a number or short phrase for
    free-form items).
    """
    return {
        "image": img,
        "image_id": str(image_id),
        "question": str(question),
        "answer": str(answer),
        "domain": domain,
        "split_origin": f"grpo.{domain}",
    }


def _flatten_math_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """lmms-lab/multimodal-open-r1-8k-verified.

    The naive `row["answer"]` is the FULL CoT trace (e.g. starts with
    "<think>..."), not the final answer. Training on that as gold makes
    the accuracy reward fire on <1% of rollouts. We must extract the
    final answer using one of three strategies, in order:

      1. Dedicated final-answer fields (some dataset variants expose this)
      2. <answer>...</answer> span inside the CoT text
      3. Last "= X" or trailing-numeric fallback

    Returns None if all strategies fail — caller will skip and oversample.
    """
    img = row.get("image") or row.get("decoded_image")
    if img is None:
        return None
    q = row.get("problem") or row.get("question") or row.get("query")
    if not q:
        return None
    img_id = row.get("id", row.get("question_id", id(row)))

    # (1) Dedicated final-answer fields
    for field in ("final_answer", "gt_answer", "ground_truth",
                  "correct_answer", "gt", "label"):
        v = row.get(field)
        if v is not None and str(v).strip():
            return _grpo_row_out(img, img_id, q, str(v).strip(), "math")

    # (2) Parse <answer>...</answer> from CoT-style text fields.
    # A length cap is applied: math gold answers in clean form are almost
    # always <= 50 characters (numerics, short expressions, single letters
    # for MC, brief unit-bearing values like "3.14 m"). Longer extractions
    # are CoT-style commentary that source dataset authors wrapped inside
    # <answer> tags ("However, the choices provided do not include 6...").
    # Such commentary cannot match what the policy produces, so we reject
    # and fall through to the numeric-trailing fallback (strategy 3), which
    # often catches the actual correct number mentioned in the commentary.
    _MATH_GOLD_MAX_LEN = 50
    for field in ("solution", "answer", "response", "output", "completion"):
        text = row.get(field)
        if not text:
            continue
        m = _GRPO_ANSWER_RE.search(str(text))
        if m:
            ans = m.group(1).strip()
            if ans and len(ans) <= _MATH_GOLD_MAX_LEN:
                return _grpo_row_out(img, img_id, q, ans, "math")

    # (3) Trailing-numeric or "= X" fallback
    for field in ("answer", "solution"):
        text = str(row.get(field, ""))
        if not text:
            continue
        # "answer is X" / "= X" at end of text
        for pat in (r"answer\s+is\s+([\-\d\.]+)",
                    r"=\s*([\-\d\.]+)\s*\.?\s*$"):
            m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                return _grpo_row_out(img, img_id, q, m.group(1), "math")
        # Last numeric token in text
        nums = re.findall(r"-?\d+\.?\d*", text)
        if nums:
            return _grpo_row_out(img, img_id, q, nums[-1], "math")

    return None


def _flatten_science_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """derek-thomas/ScienceQA.

    Gold is `row["answer"]` as an integer index (0-3) into `row["choices"]`.
    The naive loader returns this integer as a string ("0", "1", ...);
    the model never spontaneously outputs single digits for VQA so the
    accuracy reward never matches. We convert to MC-letter format:
      - Append "(A) ... (B) ... (C) ... (D) ..." to the question
      - Add "Answer with the letter ..." instruction
      - Gold becomes the letter (A/B/C/D)
    """
    img = row.get("image") or row.get("decoded_image")
    if img is None:
        return None
    q = row.get("question")
    if not q:
        return None
    ans_idx = row.get("answer")
    choices = row.get("choices") or []
    if not isinstance(ans_idx, int) or not choices or ans_idx >= len(choices):
        return None
    img_id = row.get("id", row.get("question_id", id(row)))

    opts = "\n".join(f"({chr(65 + j)}) {c}" for j, c in enumerate(choices))
    question_full = (
        f"{q}\n{opts}\nAnswer with the letter of the correct option."
    )
    gold_letter = chr(65 + ans_idx)
    return _grpo_row_out(img, img_id, question_full, gold_letter, "science")


def _flatten_general_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """HuggingFaceM4/A-OKVQA.

    Gold is split across two field families:
      - `choices` (list of 4) + `correct_choice_idx` (int 0-3) for MC
      - `direct_answers` (crowd answers, ~10 per question) for open-form

    The naive loader checks neither, returning "" for every A-OKVQA item
    (40%+ of training mix in our SMALL_LOOP config). We prefer the MC
    format for consistency with the science domain; fall back to most-
    common `direct_answer` only when MC fields are absent.
    """
    img = row.get("image") or row.get("decoded_image")
    if img is None:
        return None
    q = row.get("question")
    if not q:
        return None
    img_id = row.get("id", row.get("question_id", id(row)))

    choices = row.get("choices") or []
    correct_idx = row.get("correct_choice_idx")

    if (choices and isinstance(correct_idx, int)
            and 0 <= correct_idx < len(choices)):
        opts = "\n".join(f"({chr(65 + j)}) {c}" for j, c in enumerate(choices))
        question_full = (
            f"{q}\n{opts}\nAnswer with the letter of the correct option."
        )
        gold = chr(65 + correct_idx)
        return _grpo_row_out(img, img_id, question_full, gold, "general")

    # Fallback: most-common direct_answer
    da = row.get("direct_answers") or []
    if not isinstance(da, list) or not da:
        return None
    from collections import Counter as _Counter
    counts = _Counter(str(a).strip().lower() for a in da
                      if a and str(a).strip())
    if not counts:
        return None
    return _grpo_row_out(img, img_id, str(q), counts.most_common(1)[0][0],
                         "general")


def _flatten_grpo_row(row: Dict[str, Any], domain: str) -> Optional[Dict[str, Any]]:
    """Domain-aware row flattener.

    Each source has a distinct gold-answer schema that requires a custom
    extractor. The previous one-size-fits-all version returned empty/wrong
    gold for >90% of items, silently disabling the accuracy reward across
    most of the training mix.
    """
    if domain == "math":
        return _flatten_math_row(row)
    if domain == "science":
        return _flatten_science_row(row)
    if domain == "general":
        return _flatten_general_row(row)
    return None


def load_grpo_training_mix(cfg,
                            pope_subset: str = "random",
                            pope_exclude_image_ids: Optional[set] = None,
                            pope_exclude_items: Optional[set] = None,
                            ) -> List[Dict[str, Any]]:
    """
    Build a domain-balanced GRPO training set with proper gold extraction.

    Oversampling: each domain's raw pool is 5x its target to cover the
    per-domain skip rate from gold-extraction failures (some math rows
    have no parseable answer; some A-OKVQA rows lack both MC fields and
    direct_answers).

    Validates that:
      - Each domain hits at least 80% of its target item count
      - No item in the output has empty/whitespace-only gold
    Raises if either invariant is violated — better to fail loudly than
    silently train on a degenerate reward signal.

    Phase 2B: when cfg.data.grpo_use_pope_for_general is True, the
    "general" slot is filled with POPE items (via `load_pope_for_grpo`)
    instead of A-OKVQA. Caller passes:
      pope_subset: which POPE subset to draw from. Default "random"
        because POPE-eval consumes the entire popular subset (so popular
        items are unavailable after item-level exclusion).
      pope_exclude_image_ids: image-level exclusion (rarely useful for POPE).
      pope_exclude_items: item-level exclusion (correct mechanism for POPE).
    """
    load_dataset, _, _ = _lazy_imports()
    rng = random.Random(cfg.data.split_seed)

    out: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[str, int]] = {}

    for domain, frac in cfg.data.grpo_domain_mix.items():
        target = int(round(frac * cfg.data.grpo_train_n))

        # Phase 2B branch: replace A-OKVQA general with POPE
        if domain == "general" and cfg.data.grpo_use_pope_for_general:
            pope_items = load_pope_for_grpo(
                cfg,
                n=target,
                subset=pope_subset,
                exclude_image_ids=pope_exclude_image_ids,
                exclude_items=pope_exclude_items,
                seed=cfg.data.split_seed,
            )
            out.extend(pope_items)
            stats[domain] = {"kept": len(pope_items), "examined": len(pope_items),
                             "target": target,
                             "source": f"pope_{pope_subset}"}
            logger.info("GRPO %s (POPE-aligned, subset=%s): %d items",
                        domain, pope_subset, len(pope_items))
            continue

        src = DEFAULT_GRPO_SOURCES[domain]
        try:
            ds = load_dataset(src, split="train")
        except Exception as e:
            logger.warning("GRPO source %s for domain %s failed: %s",
                           src, domain, e)
            stats[domain] = {"kept": 0, "examined": 0, "target": target}
            continue

        # Oversample 5x (was 3x). Domain-specific extraction has higher
        # skip rates than the original naive loader because we now reject
        # items whose gold cannot be properly extracted.
        pool_size = min(len(ds), target * 5)
        rows = list(ds.shuffle(seed=cfg.data.split_seed).select(range(pool_size)))

        kept, examined = 0, 0
        for r in rows:
            examined += 1
            it = _flatten_grpo_row(r, domain)
            if it is not None and str(it.get("answer", "")).strip():
                out.append(it)
                kept += 1
            if kept >= target:
                break

        stats[domain] = {"kept": kept, "examined": examined, "target": target}
        rate = 100 * kept / max(examined, 1)
        logger.info("GRPO %s: kept %d / examined %d (%.1f%%) — target %d",
                    domain, kept, examined, rate, target)
        if kept < int(0.8 * target):
            logger.error(
                "GRPO %s: extraction rate too low (%d / %d examined = %.1f%%); "
                "domain-specific gold extractor may need updating.",
                domain, kept, examined, rate,
            )

    # Hard invariant: every item must have non-empty gold.
    empty = [it for it in out if not str(it.get("answer", "")).strip()]
    if empty:
        raise RuntimeError(
            f"GRPO build inconsistency: {len(empty)} items with empty gold "
            f"survived filtering. This must be impossible by construction; "
            f"check _flatten_grpo_row and the empty-gold filter."
        )

    rng.shuffle(out)
    logger.info("GRPO training mix: %d items total. Per-domain: %s",
                len(out), stats)
    return out


# ---------------------------------------------------------------------------
# Caching helpers (Drive-friendly)
# ---------------------------------------------------------------------------
def filter_reasoning_heavy(
    items: List[Dict[str, Any]],
    drop_domains: Optional[set] = None,
    drop_mc_suffix: bool = True,
) -> List[Dict[str, Any]]:
    """Filter a GRPO training mix to reasoning-heavy items for Experiment 1.

    The per-token VIB process reward localizes ungrounded *reasoning steps*.
    It is undefined on items that elicit single-token answers (e.g. A-OKVQA
    multiple-choice with "Answer with the letter of the correct option."),
    where there are no spans to localize. This helper removes those.

    drop_domains: domains to drop entirely (default {"general"} — the
        A-OKVQA MC items). Math and science elicit multi-step reasoning and
        are kept.
    drop_mc_suffix: also drop any item whose question contains the
        "Answer with the letter" instruction, regardless of domain, as a
        belt-and-suspenders catch.

    Returns the filtered list. Logs the before/after composition.
    """
    if drop_domains is None:
        drop_domains = {"general"}

    from collections import Counter
    before = Counter(it.get("domain", "?") for it in items)

    out = []
    for it in items:
        dom = it.get("domain", "?")
        if dom in drop_domains:
            continue
        q = str(it.get("question", ""))
        if drop_mc_suffix and "Answer with the letter" in q:
            continue
        out.append(it)

    after = Counter(it.get("domain", "?") for it in out)
    logger.info("filter_reasoning_heavy: %d → %d items", len(items), len(out))
    logger.info("  before: %s", dict(before))
    logger.info("  after:  %s", dict(after))
    return out


def cache_metadata(cfg, name: str, data: List[Dict[str, Any]]) -> str:
    """Save lightweight metadata (no images, just IDs/questions/answers)."""
    cfg.paths.ensure()
    path = os.path.join(cfg.paths.data_cache, f"{name}.json")
    light = []
    for it in data:
        light.append({k: v for k, v in it.items() if k != "image"})
    with open(path, "w") as f:
        json.dump(light, f)
    return path


# ---------------------------------------------------------------------------
# Self-tests (offline, no network, no images required)
# ---------------------------------------------------------------------------
def _selftest():
    # Test image_disjoint_split with a synthetic dataset where many questions
    # share images.
    items = []
    for img in range(20):
        for q in range(3):
            items.append({"image_id": str(img), "q": q, "txt": f"img{img}_q{q}"})
    train, val = image_disjoint_split(items, train_n=30, val_n=15, seed=0)
    assert len(train) == 30, len(train)
    assert len(val) == 15, len(val)
    train_imgs = {t["image_id"] for t in train}
    val_imgs = {v["image_id"] for v in val}
    assert not (train_imgs & val_imgs), "splitter leaked images"
    print("data_utils self-test: image_disjoint_split OK", flush=True)

    # Splitter handles missing image_id key.
    bad = [{"foo": "bar"}]
    try:
        image_disjoint_split(bad, train_n=1, val_n=0, seed=0)
        raise AssertionError("should have raised on missing image_id")
    except KeyError:
        pass
    print("data_utils self-test: KeyError on missing image_id OK", flush=True)

    # load_pope_for_eval is a network-bound loader, but we can at least
    # verify its signature and that the symbol is importable.
    from data_utils import load_pope_for_eval  # noqa: F401
    print("data_utils self-test: load_pope_for_eval importable OK", flush=True)

    # ---- Domain-specific GRPO row flatteners (synthetic, no network) ----

    # MATH: CoT-style answer field, extract via <answer> tag
    math_row = {
        "image": "fake_img",
        "problem": "What is 2+2?",
        "answer": "<think>Let me compute: 2+2 = 4.</think>\n<answer>4</answer>",
    }
    out = _flatten_grpo_row(math_row, "math")
    assert out is not None, "math <answer> tag extraction returned None"
    assert out["answer"] == "4", f"math <answer> gold: got {out['answer']!r}"
    assert out["domain"] == "math"
    print("data_utils self-test: math gold via <answer> tag OK", flush=True)

    # MATH: dedicated final_answer field takes precedence
    math_row_explicit = {
        "image": "fake",
        "problem": "test",
        "final_answer": "42",
        "answer": "<think>garbage</think>",
    }
    out = _flatten_grpo_row(math_row_explicit, "math")
    assert out["answer"] == "42", f"math final_answer: got {out['answer']!r}"
    print("data_utils self-test: math final_answer precedence OK", flush=True)

    # MATH: numeric-trailing fallback when no <answer> tag present
    math_row_trail = {
        "image": "fake",
        "problem": "test",
        "answer": "Some reasoning ending in = 7",
    }
    out = _flatten_grpo_row(math_row_trail, "math")
    assert out is not None and out["answer"] == "7", (
        f"math trailing-numeric fallback: got {out['answer'] if out else None!r}"
    )
    print("data_utils self-test: math numeric fallback OK", flush=True)

    # MATH: length cap rejects multi-sentence commentary wrapped in <answer>
    # tags, falls through to numeric fallback which catches the right number.
    math_row_commentary = {
        "image": "fake",
        "problem": "What is the value of x?",
        "answer": (
            "<think>Computing...</think>"
            "<answer>However, the correct value should be 6, since the "
            "choices provided do not include the answer we calculated.</answer>"
        ),
    }
    out = _flatten_grpo_row(math_row_commentary, "math")
    assert out is not None, "commentary-only math row should fall through, not None"
    # The <answer> content (>50 chars) is rejected; fallback extracts last
    # numeric from the text. That happens to be the right number ('6') in
    # this case, but the contract is just that we return SOMETHING short
    # and numeric, not the multi-sentence commentary.
    assert len(out["answer"]) <= 20, (
        f"math length cap not enforced: got {out['answer']!r} (len={len(out['answer'])})"
    )
    assert "However" not in out["answer"], (
        f"math commentary leaked through length cap: {out['answer']!r}"
    )
    print("data_utils self-test: math length cap rejects commentary OK", flush=True)

    # MATH: short clean <answer> still passes the length cap
    math_row_clean = {
        "image": "fake",
        "problem": "What is 2+2?",
        "answer": "<think>2+2=4</think><answer>4</answer>",
    }
    out = _flatten_grpo_row(math_row_clean, "math")
    assert out["answer"] == "4", f"short clean math: got {out['answer']!r}"
    print("data_utils self-test: math length cap preserves clean answers OK",
          flush=True)

    # MATH: unparseable row → None
    math_row_bad = {"image": "fake", "problem": "test", "answer": "no numbers no tags"}
    assert _flatten_grpo_row(math_row_bad, "math") is None
    print("data_utils self-test: math returns None on unparseable OK", flush=True)

    # SCIENCE: integer answer → MC letter, choices appended to question
    sci_row = {
        "image": "fake",
        "question": "Which ocean is highlighted?",
        "choices": ["Pacific", "Atlantic", "Indian", "Arctic"],
        "answer": 2,
    }
    out = _flatten_grpo_row(sci_row, "science")
    assert out is not None, "science extraction returned None"
    assert out["answer"] == "C", f"science gold: got {out['answer']!r}"
    assert "(C) Indian" in out["question"], (
        "science choices not appended to question:\n" + out["question"]
    )
    assert "Answer with the letter" in out["question"]
    print("data_utils self-test: science MC extraction OK", flush=True)

    # SCIENCE: missing choices → None
    sci_bad = {"image": "fake", "question": "test", "answer": 0}
    assert _flatten_grpo_row(sci_bad, "science") is None
    print("data_utils self-test: science returns None on missing choices OK",
          flush=True)

    # GENERAL: MC fields take precedence
    gen_mc = {
        "image": "fake",
        "question": "What is the man riding?",
        "choices": ["car", "bicycle", "horse", "skateboard"],
        "correct_choice_idx": 1,
        "direct_answers": ["bike", "bicycle"],
    }
    out = _flatten_grpo_row(gen_mc, "general")
    assert out is not None, "general MC extraction returned None"
    assert out["answer"] == "B", f"general MC gold: got {out['answer']!r}"
    assert "(B) bicycle" in out["question"]
    print("data_utils self-test: general MC extraction OK", flush=True)

    # GENERAL: direct_answers fallback when MC fields absent
    gen_direct = {
        "image": "fake",
        "question": "What color is the sky?",
        "direct_answers": ["blue", "blue", "Blue", "cyan", "blue"],
    }
    out = _flatten_grpo_row(gen_direct, "general")
    assert out is not None
    assert out["answer"] == "blue", f"general direct: got {out['answer']!r}"
    print("data_utils self-test: general direct-answers fallback OK", flush=True)

    # GENERAL: no MC and no direct_answers → None
    gen_bad = {"image": "fake", "question": "test"}
    assert _flatten_grpo_row(gen_bad, "general") is None
    print("data_utils self-test: general returns None on no-gold OK", flush=True)

    # Unknown domain → None
    assert _flatten_grpo_row({"image": "fake", "question": "?"}, "garbage") is None
    print("data_utils self-test: unknown domain returns None OK", flush=True)


if __name__ == "__main__":
    _selftest()
