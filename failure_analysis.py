"""
failure_analysis.py — qualitative analysis of the trained model's behavior.

Section 4 of the paper needs a figure showing what kinds of cases VIB-self-reward
helps with relative to vanilla GRPO. We bucket eval items by the cross product

       (VIB grounding score: high vs low)  ×  (model answer: correct vs wrong)

into four buckets:

  - HIGH-CORRECT : grounded reasoning, correct answer  → model healthy
  - HIGH-WRONG   : grounded reasoning but wrong       → reasoning failure
  - LOW-CORRECT  : ungrounded but lucky               → spurious correctness
  - LOW-WRONG    : ungrounded and wrong               → hallucination

For each bucket we sample K items, dump (image, question, gold, prediction,
g-score) into a JSON manifest + render a 2x5 grid figure to disk. The
figure is the qualitative artifact for the paper.

Also produces a "delta" analysis: which questions vanilla-GRPO got wrong and
VIB-GRPO got right, and vice versa — these are the most informative cases for
the discussion section.

This module has no training-time dependencies; it operates on saved
predictions and saved VIB scores. Run it AFTER all eval runs are done.
"""
from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------
@dataclass
class FailureBucket:
    name: str
    items: List[Dict[str, Any]]
    description: str


def bucket_by_grounding_and_correctness(
    items: List[Dict[str, Any]],
    g_threshold: float = 0.5,
    g_key: str = "vib_grounding",
    correct_key: str = "is_correct",
) -> Dict[str, FailureBucket]:
    """
    Items must already have:
      - g_key (float in [0, 1])
      - correct_key (bool/int)
      - image, question, answer, prediction (for the figure rendering)
    """
    high_correct, high_wrong = [], []
    low_correct,  low_wrong  = [], []
    skipped = 0
    for it in items:
        if g_key not in it or correct_key not in it:
            skipped += 1
            continue
        g = float(it[g_key])
        ok = bool(it[correct_key])
        if g >= g_threshold and ok:    high_correct.append(it)
        elif g >= g_threshold:         high_wrong.append(it)
        elif ok:                       low_correct.append(it)
        else:                          low_wrong.append(it)

    if skipped:
        logger.warning("bucket: skipped %d items missing %s/%s",
                       skipped, g_key, correct_key)

    return {
        "high_correct": FailureBucket(
            "high_correct", high_correct,
            "VIB-grounded reasoning AND correct → healthy."
        ),
        "high_wrong": FailureBucket(
            "high_wrong", high_wrong,
            "VIB-grounded reasoning BUT wrong → reasoning failure (not perception)."
        ),
        "low_correct": FailureBucket(
            "low_correct", low_correct,
            "Ungrounded BUT lucky correct → spurious correctness; concerning."
        ),
        "low_wrong": FailureBucket(
            "low_wrong", low_wrong,
            "Ungrounded AND wrong → genuine hallucination case."
        ),
    }


# ---------------------------------------------------------------------------
# Sample K from each bucket, deterministic
# ---------------------------------------------------------------------------
def sample_per_bucket(
    buckets: Dict[str, FailureBucket],
    k: int = 5,
    seed: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically sample up to k items per bucket."""
    rng = random.Random(seed)
    out = {}
    for name, b in buckets.items():
        if len(b.items) <= k:
            out[name] = list(b.items)
        else:
            out[name] = rng.sample(b.items, k)
    return out


# ---------------------------------------------------------------------------
# Method-delta analysis: where VIB and vanilla disagree
# ---------------------------------------------------------------------------
def method_delta(
    vib_items: List[Dict[str, Any]],
    vanilla_items: List[Dict[str, Any]],
    correct_key: str = "is_correct",
    id_key: str = "image_id",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Return:
      - vib_wins   : items VIB got right that vanilla got wrong
      - vanilla_wins: items vanilla got right that VIB got wrong
      - both_correct, both_wrong (for completeness)

    Items joined on id_key + question (since one image can have many Qs).
    """
    def _key(it):
        return (str(it.get(id_key)), str(it.get("question", ""))[:200])

    by_key_vib = {_key(it): it for it in vib_items}
    by_key_van = {_key(it): it for it in vanilla_items}
    common = set(by_key_vib) & set(by_key_van)

    vib_wins, vanilla_wins, both_correct, both_wrong = [], [], [], []
    for k in common:
        v_ok = bool(by_key_vib[k].get(correct_key, False))
        a_ok = bool(by_key_van[k].get(correct_key, False))
        merged = {**by_key_van[k], "vib_pred": by_key_vib[k].get("prediction"),
                  "vanilla_pred": by_key_van[k].get("prediction"),
                  "vib_correct": v_ok, "vanilla_correct": a_ok,
                  "vib_grounding": by_key_vib[k].get("vib_grounding")}
        if v_ok and not a_ok:    vib_wins.append(merged)
        elif a_ok and not v_ok:  vanilla_wins.append(merged)
        elif v_ok and a_ok:      both_correct.append(merged)
        else:                    both_wrong.append(merged)

    logger.info(
        "method_delta over %d common items: vib_wins=%d, vanilla_wins=%d, "
        "both_correct=%d, both_wrong=%d",
        len(common), len(vib_wins), len(vanilla_wins),
        len(both_correct), len(both_wrong),
    )
    return {
        "vib_wins": vib_wins,
        "vanilla_wins": vanilla_wins,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


# ---------------------------------------------------------------------------
# Figure rendering
# ---------------------------------------------------------------------------
def render_qualitative_figure(
    samples: Dict[str, List[Dict[str, Any]]],
    out_path: str,
    title: Optional[str] = None,
    cols_per_row: int = 5,
    image_key: str = "image",
) -> str:
    """
    Render a grid: one row per bucket, K columns of (image | caption).

    Each sample shows the image with question + prediction + grounding score
    overlaid as a caption. Output saved to out_path (PNG).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")          # headless on Colab
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("failure_analysis.render_qualitative_figure requires "
                          "matplotlib. pip install matplotlib") from e

    bucket_names = ["high_correct", "high_wrong", "low_correct", "low_wrong"]
    nrows = len(bucket_names)
    ncols = cols_per_row

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows), squeeze=False
    )

    bucket_titles = {
        "high_correct": "g≥0.5 ∧ correct",
        "high_wrong":   "g≥0.5 ∧ wrong",
        "low_correct":  "g<0.5 ∧ correct",
        "low_wrong":    "g<0.5 ∧ wrong",
    }

    for r, bn in enumerate(bucket_names):
        items = samples.get(bn, [])
        for c in range(ncols):
            ax = axes[r][c]
            ax.axis("off")
            if c == 0:
                # Bucket label on the left
                ax.text(-0.05, 0.5, bucket_titles.get(bn, bn),
                        transform=ax.transAxes, fontsize=11,
                        ha="right", va="center", rotation=0)
            if c < len(items):
                it = items[c]
                img = it.get(image_key)
                if img is not None:
                    try:
                        ax.imshow(img)
                    except Exception:
                        # PIL image as bytes etc.
                        try:
                            ax.imshow(np.asarray(img))
                        except Exception:
                            pass
                q = (it.get("question") or "")[:60]
                pred = (str(it.get("prediction") or ""))[:40]
                gold = (str(it.get("answer") or ""))[:40]
                g_score = it.get("vib_grounding")
                gs_txt = f"g={g_score:.2f}" if g_score is not None else ""
                cap = f"Q: {q}\n→ {pred}\n(gt: {gold})  {gs_txt}"
                ax.set_title(cap, fontsize=7, loc="left", wrap=True)

    if title:
        fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Save lightweight manifest (no images)
# ---------------------------------------------------------------------------
def save_manifest(samples: Dict[str, List[Dict[str, Any]]], path: str) -> None:
    """Save a JSON manifest of sampled items, stripping the image objects."""
    light = {}
    for bn, items in samples.items():
        light[bn] = []
        for it in items:
            row = {k: v for k, v in it.items() if k != "image"}
            # Coerce numpy types for JSON
            for k, v in list(row.items()):
                if isinstance(v, (np.floating,)): row[k] = float(v)
                elif isinstance(v, (np.integer,)): row[k] = int(v)
            light[bn].append(row)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(light, f, indent=2)


# ---------------------------------------------------------------------------
# End-to-end driver
# ---------------------------------------------------------------------------
def analyze_and_render(
    items: List[Dict[str, Any]],
    out_dir: str,
    g_threshold: float = 0.5,
    k_per_bucket: int = 5,
    figure_title: Optional[str] = None,
) -> Dict[str, Any]:
    """One-shot: bucket → sample → save manifest → render figure."""
    os.makedirs(out_dir, exist_ok=True)
    buckets = bucket_by_grounding_and_correctness(items, g_threshold=g_threshold)
    samples = sample_per_bucket(buckets, k=k_per_bucket)

    bucket_counts = {n: len(b.items) for n, b in buckets.items()}
    save_manifest(samples, os.path.join(out_dir, "qualitative_samples.json"))
    fig_path = os.path.join(out_dir, "qualitative_grid.png")

    try:
        render_qualitative_figure(samples, fig_path, title=figure_title)
        rendered = True
    except ImportError as e:
        logger.warning("Figure not rendered (matplotlib missing): %s", e)
        rendered = False

    summary = {
        "bucket_counts": bucket_counts,
        "samples_per_bucket": {n: len(s) for n, s in samples.items()},
        "figure_rendered": rendered,
        "figure_path": fig_path if rendered else None,
        "manifest_path": os.path.join(out_dir, "qualitative_samples.json"),
        "g_threshold": g_threshold,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Self-test (no images, no matplotlib needed)
# ---------------------------------------------------------------------------
def _selftest():
    # Synthetic items with known bucket distribution
    items = []
    rng = random.Random(0)
    for i in range(40):
        g = rng.uniform(0, 1)
        ok = rng.random() > 0.4
        items.append({
            "image": None, "image_id": str(i),
            "question": f"Q{i}?", "answer": str(i),
            "prediction": str(i if ok else i + 1),
            "vib_grounding": g, "is_correct": ok,
        })
    buckets = bucket_by_grounding_and_correctness(items, g_threshold=0.5)
    total = sum(len(b.items) for b in buckets.values())
    assert total == 40, total
    print(
        f"failure_analysis self-test: bucketing OK ("
        f"hc={len(buckets['high_correct'].items)}, "
        f"hw={len(buckets['high_wrong'].items)}, "
        f"lc={len(buckets['low_correct'].items)}, "
        f"lw={len(buckets['low_wrong'].items)})",
        flush=True,
    )

    # Sampling deterministic & capped
    s1 = sample_per_bucket(buckets, k=3, seed=42)
    s2 = sample_per_bucket(buckets, k=3, seed=42)
    for bn in buckets:
        assert s1[bn] == s2[bn], f"non-determinism in bucket {bn}"
        assert len(s1[bn]) <= 3
    print("failure_analysis self-test: sampling deterministic OK", flush=True)

    # method_delta
    vib_items = []
    van_items = []
    for i in range(20):
        vib_items.append({
            "image_id": str(i), "question": f"Q{i}?", "prediction": "v",
            "vib_grounding": 0.7, "is_correct": (i % 2 == 0),
        })
        van_items.append({
            "image_id": str(i), "question": f"Q{i}?", "prediction": "a",
            "is_correct": (i % 3 == 0),
        })
    delta = method_delta(vib_items, van_items)
    # Items where VIB right & vanilla wrong: i even & i not div by 3
    expected_vib_wins = sum(
        1 for i in range(20) if i % 2 == 0 and i % 3 != 0
    )
    assert len(delta["vib_wins"]) == expected_vib_wins, (
        len(delta["vib_wins"]), expected_vib_wins
    )
    print(
        f"failure_analysis self-test: method_delta OK "
        f"(vib_wins={len(delta['vib_wins'])}, "
        f"vanilla_wins={len(delta['vanilla_wins'])}, "
        f"both_correct={len(delta['both_correct'])}, "
        f"both_wrong={len(delta['both_wrong'])})",
        flush=True,
    )

    # save_manifest round trips, strips images
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.json")
        save_manifest(s1, path)
        with open(path) as f:
            data = json.load(f)
        for bn, rows in data.items():
            for r in rows:
                assert "image" not in r, "image not stripped"
    print("failure_analysis self-test: manifest serialization OK", flush=True)


if __name__ == "__main__":
    _selftest()
