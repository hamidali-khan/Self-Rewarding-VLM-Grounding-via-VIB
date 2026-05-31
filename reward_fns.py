"""
reward_fns.py — TRL-compatible reward functions.

TRL's GRPOTrainer accepts a list of reward callables, each with signature:

    reward_fn(prompts, completions, **kwargs) -> List[float]

`prompts` and `completions` are batched lists. `kwargs` carries any extra
columns from the dataset (we use this to pass the ground-truth answer and the
image). TRL multiplies each reward by its weight in `reward_weights` and sums.

We expose four callables:

  - `make_accuracy_reward(answer_key)`   — exact-match / numeric tolerant
  - `make_format_reward(spec)`           — structured-output format adherence
  - `make_vib_grounding_reward(...)`     — OUR contribution
  - `make_visionsr1_visual_reward(...)`  — Vision-SR1 second-pass self-reward

All factories return picklable closures. The VIB and SR1 rewards do extra
forward passes on the model — these run in `torch.inference_mode()` and re-use
the SAME model the trainer holds (TRL exposes it via the trainer instance,
which we capture lazily through a global handle set by `grpo_runner.py` before
`trainer.train()`). This avoids loading two copies of the 3B model into memory.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy global handle to the TRL trainer (set in grpo_runner.py)
# ---------------------------------------------------------------------------
class _TrainerHandle:
    """Thread-safe singleton holder for the active trainer instance.

    GRPOTrainer doesn't expose itself to reward_funcs by default. We set this
    before train(), and the reward callables read it. There is exactly one
    trainer per process so this is safe.
    """
    _lock = threading.Lock()
    _instance: Any = None

    @classmethod
    def set(cls, trainer):
        with cls._lock:
            cls._instance = trainer

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                raise RuntimeError(
                    "TrainerHandle empty — set it before training starts."
                )
            return cls._instance

    @classmethod
    def clear(cls):
        with cls._lock:
            cls._instance = None


# ---------------------------------------------------------------------------
# Helper: extract the model's final answer span from a structured completion
# ---------------------------------------------------------------------------
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)
VISUAL_RE = re.compile(
    r"<visual_reasoning>\s*(.*?)\s*</visual_reasoning>", re.DOTALL | re.IGNORECASE
)


def extract_answer_span(text: str) -> Optional[str]:
    m = ANSWER_RE.search(text or "")
    return m.group(1).strip() if m else None


def extract_visual_reasoning(text: str) -> Optional[str]:
    m = VISUAL_RE.search(text or "")
    return m.group(1).strip() if m else None


def _extract_user_text_from_prompt(p) -> str:
    """Pull the human-readable question text out of TRL's prompt structure."""
    if isinstance(p, str):
        return p
    if isinstance(p, list) and p:
        # Conversational: find last user message with a text part
        for msg in reversed(p):
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                texts = [c.get("text", "") for c in content
                         if isinstance(c, dict) and c.get("type") == "text"]
                if texts:
                    return " ".join(texts)
    return ""


# ---------------------------------------------------------------------------
# Accuracy reward
# ---------------------------------------------------------------------------
def _normalize_answer(s: str) -> str:
    s = (s or "").strip().lower()
    # Strip surrounding punctuation, common articles, latex math markers
    s = re.sub(r"[\.\!\?,;:\$\(\)\[\]\\]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _numeric_match(pred: str, gold: str, atol: float = 1e-3) -> Optional[bool]:
    """If both pred and gold are numeric, compare with tolerance. Else None."""
    try:
        return abs(float(pred) - float(gold)) <= atol
    except (ValueError, TypeError):
        return None


def make_accuracy_reward(answer_key: str = "answer") -> Callable:
    """
    Reward = 1.0 if the <answer>…</answer> span matches the ground truth
    (string equality after normalization, or numeric equality with tolerance),
    else 0.0.

    Falls back to comparing the entire completion against the gold answer
    when no <answer> tag is present.
    """
    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        # `completions` from TRL VLM training are list-of-lists-of-dicts:
        # [[{"role": "assistant", "content": "..."}], ...]
        gold = kwargs.get(answer_key, [None] * len(completions))
        out = []
        for c, g in zip(completions, gold):
            text = _completion_to_text(c)
            ans = extract_answer_span(text)
            cand = ans if ans is not None else text
            cand_raw = (cand or "").strip()
            gold_raw = str(g).strip() if g is not None else ""
            # Numeric match uses RAW strings (decimals intact).
            num = _numeric_match(cand_raw, gold_raw)
            if num is True:
                out.append(1.0)
                continue
            if num is False:
                out.append(0.0)
                continue
            # Otherwise normalize for fuzzy/exact string match.
            cand_n = _normalize_answer(cand_raw)
            gold_n = _normalize_answer(gold_raw)
            hit = (cand_n == gold_n) or (
                gold_n != "" and gold_n in cand_n.split()
            )
            out.append(1.0 if hit else 0.0)
        return out
    return reward_fn


# ---------------------------------------------------------------------------
# Format reward
# ---------------------------------------------------------------------------
def make_format_reward(
    require_visual: bool = False,
    require_think: bool = True,
    require_answer: bool = True,
) -> Callable:
    """
    Reward in {0.0, 0.5, 1.0} based on structured-output adherence.

    Vision-SR1 expects: <visual_reasoning>…</> <think>…</> <answer>…</>
    Vanilla GRPO usually expects: <think>…</> <answer>…</>

    Toggle via the require_* flags so the same reward function fits both.
    """
    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        out = []
        for c in completions:
            text = _completion_to_text(c)
            score = 0.0
            tot = 0
            if require_visual:
                tot += 1
                if VISUAL_RE.search(text):
                    score += 1
            if require_think:
                tot += 1
                if THINK_RE.search(text):
                    score += 1
            if require_answer:
                tot += 1
                if ANSWER_RE.search(text):
                    score += 1
            out.append(score / max(tot, 1))
        return out
    return reward_fn


def _completion_to_text(c) -> str:
    """Robustly turn TRL's completion shape into a string."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        # Conversational format: [{"role": "assistant", "content": "..."}]
        if c and isinstance(c[0], dict):
            return c[-1].get("content", "")
        return " ".join(map(str, c))
    if isinstance(c, dict):
        return c.get("content", "")
    return str(c)


# ---------------------------------------------------------------------------
# VIB grounding reward — OUR core contribution
# ---------------------------------------------------------------------------
def make_vib_grounding_reward(
    vib_module,
    cfg,                                    # RunConfig
    image_key: str = "image",
    feature_position: str = "last_answer",
    layer_indices: Optional[List[int]] = None,
    untagged_override: float = 0.0,
    reward_extraction: str = "sigmoid",
) -> Callable:
    """
    Build a reward callable that:
      1. takes the rolled-out completions
      2. forwards (image, prompt + completion) through the policy model with
         attention hooks active
      3. extracts the per-head, per-layer pre-projection outputs at the chosen
         token position
      4. queries the frozen VIB to get a grounding score g ∈ [0, 1]

    Returns g as the per-completion reward.

    reward_extraction:
      "sigmoid"           — g = 1 − sigmoid(logit). Original, calibrated for
                            discrimination; saturates on OOD inputs.
      "group_normalized"  — within each call (assumed = one GRPO group),
                            z-score the signed logit and pass through sigmoid.
                            Guarantees within-group variance even when raw
                            logits are saturated. Required when the probe is
                            applied to inputs outside its training distribution
                            (Phase 2B finding).

    Notes:
      - The trainer model is fetched lazily through TrainerHandle.
      - We use torch.inference_mode() — the VIB does not contribute gradients.
      - Falls back to a uniform 0.5 reward if the model can't be reached
        (e.g., during dry-run validation), so training can proceed but the
        reward signal is uninformative; we log loudly.

    Untagged-completion override
    ----------------------------
    When `feature_position == "answer_end"` and a completion lacks the
    `</answer>` tag, `extract_features_for_completion` falls back to
    `last_answer`. At that position the probe saturates near 1.0 on OOD
    rollouts (Phase 1 D4), so the fallback path was producing falsely-high
    VIB rewards for format-noncompliant completions — a perverse incentive
    that taught the policy to drop tag usage. We now override the VIB score
    for any completion missing `</answer>` with `untagged_override` (default
    0.0), so format reward can do its job uncontested. This applies only
    when feature_position requires tags (currently: "answer_end").
    """
    from model_utils import AttentionExtractor, extract_features_for_completion

    # Untagged-completion override applies regardless of feature_position.
    # Phase 2A diagnostics confirmed that completions lacking </answer> are
    # format failures regardless of where features are extracted, and should
    # always be penalized in the VIB reward (format reward handles the
    # separate question of "did the model produce tags").
    apply_untagged_override = True

    # We move VIB to the trainer device on first call.
    vib_state = {"placed": False}

    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        try:
            trainer = _TrainerHandle.get()
        except RuntimeError:
            logger.warning(
                "VIB reward: TrainerHandle not set; returning neutral 0.5."
            )
            return [0.5] * len(completions)

        model = trainer.model
        processor = trainer.processing_class
        device = next(model.parameters()).device

        if not vib_state["placed"]:
            vib_module.to(device).eval()
            vib_state["placed"] = True

        images = kwargs.get(image_key)
        if images is None:
            logger.warning("VIB reward: no images in kwargs; returning 0.5")
            return [0.5] * len(completions)

        # Pull questions from the prompt structure. TRL passes prompts as
        # conversation lists for VLM data.
        questions = [_extract_user_text_from_prompt(p) for p in prompts]

        completion_texts = [_completion_to_text(c) for c in completions]

        # Some completions may be empty / malformed. Guard.
        if any(not ct for ct in completion_texts):
            logger.debug("VIB reward: %d empty completions",
                         sum(1 for ct in completion_texts if not ct))

        # Detect untagged completions for downstream override. We use the
        # raw completion text; in the Phase 2A sanity check on B0 rollouts
        # this matched the token-level finder exactly (13/13). If the
        # tokenizer ever splits </answer> in a way that text-level finds
        # it but token-level doesn't, the override won't apply for that
        # item; the worst case is one stray saturated reward per batch.
        if apply_untagged_override:
            has_tag = ["</answer>" in ct for ct in completion_texts]
        else:
            has_tag = [True] * len(completion_texts)

        try:
            extractor = AttentionExtractor(model, layer_indices=layer_indices)
            with torch.inference_mode():
                feats = extract_features_for_completion(
                    model=model,
                    processor=processor,
                    extractor=extractor,
                    images=images,
                    questions=questions,
                    completions=completion_texts,
                    cfg=cfg,
                    feature_position=feature_position,
                )
                v = feats.tensor.to(device).float()

                if reward_extraction == "sigmoid":
                    # Original: 1 − sigmoid(logit) = P(grounded)
                    g = vib_module.grounding_score(v)

                elif reward_extraction == "group_normalized":
                    # Pull only the logit out of the dict, immediately
                    # detach + clone, then drop the dict so the other
                    # tensors (mu, logvar, z) are freed right away.
                    # Important under inference_mode for fragmentation
                    # reduction during long GRPO runs.
                    out = vib_module(v, sample=False)
                    logits = out["logit"].detach().clone()
                    del out
                    # Sign convention: higher logit = more hallucinated.
                    # Flip so higher = more grounded.
                    g_signed = -logits
                    del logits
                    # Z-score within the call (= within one GRPO group).
                    g_mean = g_signed.mean()
                    g_std = g_signed.std(unbiased=False) + 1e-6
                    z = (g_signed - g_mean) / g_std
                    del g_signed, g_mean, g_std
                    # Map z back to [0,1] so alpha_grounding weighting
                    # stays interpretable. Within-group spread preserved.
                    g = torch.sigmoid(z)
                    del z

                else:
                    raise ValueError(
                        f"unknown reward_extraction: {reward_extraction!r}; "
                        f"expected 'sigmoid' or 'group_normalized'"
                    )

                # NaN guard (can occur if std = 0 on a fully-degenerate group)
                g = torch.nan_to_num(g, nan=0.5, posinf=1.0, neginf=0.0)
                scores = [float(x) for x in g.cpu().tolist()]
                # Release the feature tensor and reward tensor before exiting
                # inference_mode. The hooks installed by AttentionExtractor
                # can keep references alive otherwise.
                del v, g, feats

                # Override untagged completions to the fixed value so format
                # reward isn't overwhelmed by saturated fallback scores.
                if apply_untagged_override:
                    n_overridden = 0
                    for i, h in enumerate(has_tag):
                        if not h:
                            scores[i] = float(untagged_override)
                            n_overridden += 1
                    if n_overridden > 0:
                        logger.debug(
                            "VIB reward: overrode %d/%d untagged completions "
                            "to %.3f", n_overridden, len(scores),
                            untagged_override,
                        )

                return scores
        except Exception as e:
            logger.exception("VIB reward forward failed: %s — returning 0.5", e)
            return [0.5] * len(completions)

    reward_fn.__name__ = "vib_grounding_reward"
    return reward_fn


# ---------------------------------------------------------------------------
# Vision-SR1 dual-pass visual reward
# ---------------------------------------------------------------------------
def make_visionsr1_visual_reward(
    sr1_cfg,
    answer_key: str = "answer",
) -> Callable:
    """
    Vision-SR1 second-pass: re-prompt model with (question, visual_reasoning_text)
    only — no image — and check if the answer derived from text alone matches GT.

    Returns 1.0 if the second-pass answer matches gold (numeric tolerance, exact
    string, or token-level substring), else 0.0. Returns 0.0 if no visual
    reasoning span is present in the rollout.

    Three correctness-critical details (each was a bug at one point):

      1. Use the bare tokenizer for the text-only second pass, NOT the
         multimodal processor with `text=...`. On Qwen2.5-VL, the multimodal
         processor's text-only path is poorly supported — it can either error
         on missing images or produce a `BatchFeature` that `generate()`
         silently mishandles (position-id paths assume image tokens are
         present). The bare tokenizer is the right tool when there's no
         image to process.

      2. Keep the LoRA adapter active and just toggle model.eval(). This is
         faithful to Vision-SR1 §2.2 (the judge IS the policy, not a frozen
         base) and avoids PEFT-version-specific failures with disable_adapter
         on a 4-bit quantized base.

      3. Use fuzzy/numeric matching, not strict normalized-string equality.
         Strict equality on free-form MathVista/MMStar answers ("3.14" vs
         "3.140", or "the cat" vs "cat") collapses the visual reward to zero
         on virtually every rollout — this was the "late-discovered Vision-SR1
         reward bug" in the mid-loop run.

    Diagnostic logging: exceptions are logged at WARNING level (not DEBUG) so
    failures are visible under the default INFO logging configuration. The
    first successful call also logs a one-shot diagnostic showing
    (visual, pred, gold) so you can confirm the second pass is producing
    real text and the matching logic is firing as expected.
    """
    _first_call_done = {"value": False}

    def reward_fn(prompts, completions, **kwargs) -> List[float]:
        trainer = _TrainerHandle.get()
        model = trainer.model
        processor = trainer.processing_class
        tok = processor.tokenizer
        device = next(model.parameters()).device

        gold = kwargs.get(answer_key, [None] * len(completions))
        out: List[float] = []
        for p, c, g in zip(prompts, completions, gold):
            text = _completion_to_text(c)
            visual = extract_visual_reasoning(text) or ""
            if not visual:
                out.append(0.0)
                continue

            question = _extract_user_text_from_prompt(p)

            try:
                # Plain-string content, NOT list-of-dicts. The latter triggers
                # the multimodal chat-template branch on Qwen2.5-VL which can
                # emit image tokens even with no image present.
                msgs = [
                    {"role": "user",
                     "content": (
                         f"Visual description: {visual}\n\n"
                         f"Based ONLY on the visual description above, answer "
                         f"the question. Respond with the answer wrapped in "
                         f"<answer>...</answer> tags.\n\n"
                         f"Question: {question}"
                     )},
                ]
                t = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                # Bare tokenizer — no image preprocessing, no BatchFeature
                # surprises. Returns input_ids + attention_mask in recent
                # transformers; both move to device cleanly via the dict comp.
                enc = tok(t, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in enc.items()}

                was_training = model.training
                try:
                    model.eval()
                    with torch.inference_mode():
                        gen = model.generate(
                            **inputs,
                            max_new_tokens=128,
                            do_sample=False,
                            pad_token_id=(tok.pad_token_id
                                          if tok.pad_token_id is not None
                                          else tok.eos_token_id),
                        )
                finally:
                    if was_training:
                        model.train()

                resp = tok.decode(
                    gen[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                pred = extract_answer_span(resp) or resp

                # One-shot diagnostic on first successful call — confirms the
                # second pass actually produced text and lets you eyeball
                # whether the matching logic should fire 1.0 or 0.0 for this
                # (pred, gold) pair.
                if not _first_call_done["value"]:
                    logger.warning(
                        "[SR1 first-call diagnostic] visual=%r pred=%r gold=%r",
                        visual[:100], pred[:100], str(g or "")[:100],
                    )
                    _first_call_done["value"] = True

                cand_raw = (pred or "").strip()
                gold_raw = str(g or "").strip()

                # Numeric match (preserves decimals like "3.14" vs "3.140")
                num = _numeric_match(cand_raw, gold_raw)
                if num is True:
                    out.append(1.0); continue
                if num is False:
                    out.append(0.0); continue

                # Fuzzy: normalized exact / token-level substring
                cand_n = _normalize_answer(cand_raw)
                gold_n = _normalize_answer(gold_raw)
                hit = (
                    (cand_n == gold_n) or
                    (gold_n != "" and gold_n in cand_n) or
                    (gold_n != "" and gold_n in cand_n.split())
                )
                out.append(1.0 if hit else 0.0)
            except Exception as e:
                # WARNING (not DEBUG) so failures are visible under the
                # notebook's default INFO logging. Include exception type to
                # distinguish e.g. TypeError from CUDA OOM from template errors.
                logger.warning("SR1 second-pass failed: %s: %s",
                               type(e).__name__, str(e)[:200])
                out.append(0.0)
        return out

    reward_fn.__name__ = "visionsr1_visual_reward"
    return reward_fn


# ---------------------------------------------------------------------------
# Self-tests (no GPU, no model needed)
# ---------------------------------------------------------------------------
def _selftest():
    # accuracy_reward — exact match
    acc = make_accuracy_reward(answer_key="answer")
    out = acc(
        prompts=["x"] * 4,
        completions=[
            [{"role": "assistant", "content": "<think>...</think><answer>cat</answer>"}],
            [{"role": "assistant", "content": "<answer>3.14</answer>"}],
            [{"role": "assistant", "content": "<answer>3.1400</answer>"}],
            [{"role": "assistant", "content": "<answer>dog</answer>"}],
        ],
        answer=["cat", "3.14", "3.14", "cat"],
    )
    assert out == [1.0, 1.0, 1.0, 0.0], out
    print("reward_fns self-test: accuracy_reward OK", flush=True)

    # format_reward — partial credit
    fmt = make_format_reward(require_visual=True, require_think=True,
                             require_answer=True)
    out = fmt(
        prompts=["x"] * 3,
        completions=[
            [{"role": "assistant",
              "content": "<visual_reasoning>v</visual_reasoning>"
                         "<think>t</think><answer>a</answer>"}],
            [{"role": "assistant",
              "content": "<think>t</think><answer>a</answer>"}],
            [{"role": "assistant", "content": "no tags"}],
        ],
    )
    assert abs(out[0] - 1.0) < 1e-6
    assert abs(out[1] - 2/3) < 1e-6
    assert abs(out[2] - 0.0) < 1e-6
    print("reward_fns self-test: format_reward OK", flush=True)

    # extract_answer_span — empty / malformed inputs
    assert extract_answer_span("") is None
    assert extract_answer_span("<answer> hello </answer>") == "hello"
    assert extract_answer_span("garbage no tags") is None
    assert extract_answer_span(None) is None  # type: ignore
    print("reward_fns self-test: extractors OK", flush=True)

    # _extract_user_text_from_prompt — all TRL prompt shapes
    assert _extract_user_text_from_prompt("plain") == "plain"
    assert _extract_user_text_from_prompt([
        {"role": "user", "content": "hi"}
    ]) == "hi"
    assert _extract_user_text_from_prompt([
        {"role": "user",
         "content": [{"type": "image"},
                     {"type": "text", "text": "What is this?"}]}
    ]) == "What is this?"
    assert _extract_user_text_from_prompt([]) == ""
    assert _extract_user_text_from_prompt(None) == ""
    print("reward_fns self-test: prompt-question extractor OK", flush=True)

    # _completion_to_text — robust to all TRL shapes
    assert _completion_to_text("plain string") == "plain string"
    assert _completion_to_text([{"role": "assistant", "content": "x"}]) == "x"
    assert _completion_to_text({"content": "y"}) == "y"
    print("reward_fns self-test: completion-shape robustness OK", flush=True)

    # TrainerHandle — get without set raises
    _TrainerHandle.clear()
    try:
        _TrainerHandle.get()
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    _TrainerHandle.set(object())  # any non-None
    assert _TrainerHandle.get() is not None
    _TrainerHandle.clear()
    print("reward_fns self-test: TrainerHandle OK", flush=True)


if __name__ == "__main__":
    _selftest()
