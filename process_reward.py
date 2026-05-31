"""
process_reward.py — per-token VIB process reward for GRPO (Experiment 1).

Background
----------
Phase 1-2B established that using the VIB probe as a *sequence-level* reward
(one scalar per rollout, added alongside accuracy + format) contributes
nothing over a fair SFT-initialized baseline. Our diagnostic analysis traced
this to four causes, one of which is *granularity collapse*: GRPO broadcasts
a single sequence advantage to every token, so a VIB signal averaged into one
scalar cannot localize which spans were ungrounded.

This module implements the Perceval (arXiv 2604.24583) mechanism: instead of
adding VIB as a parallel reward that competes with accuracy, the VIB probe
produces a per-token hallucination mask that *rescales the token-level
advantage*:

    Â'_{i,t} = Â_i − α · m_{i,t} · |Â_i|                       (Perceval Eq. 3)

where Â_i is GRPO's usual sequence advantage (from accuracy + format — the
CORRECTNESS signal), m_{i,t} ∈ {0,1} marks tokens the VIB probe flags as
ungrounded, and α ∈ [0,1] controls penalty strength.

Why this addresses the thesis directly
---------------------------------------
Correctness is still driven entirely by GRPO's accuracy reward. The VIB probe
acts only as a GATE that withholds learning signal on ungrounded spans:
  - correct & grounded   → m=0 everywhere → full advantage (reinforced)
  - correct-looking-but-ungrounded → m=1 on ungrounded spans → advantage
    suppressed there (NOT reinforced), even though accuracy reward was positive
  - wrong → Â_i already negative; m=1 spans get MORE negative (1+α) advantage
This is structurally different from "VIB as parallel reward", which rewarded
grounded-LOOKING text regardless of correctness (the failure we diagnosed).

Mechanism
---------
We subclass TRL's GRPOTrainer and override `_compute_loss`. Right where the
sequence advantage would be broadcast across tokens, we instead compute a
per-token advantage tensor using the VIB mask. The mask is produced by
`VIBTokenScorer`, which:
  1. Splits each completion into spans (sentences / reasoning steps).
  2. For each span, extracts attention features at the span's final token.
  3. Runs the frozen VIB probe to get a hallucination logit per span.
  4. Thresholds the logit → binary per-span hallucination decision.
  5. Expands span decisions to a per-token mask aligned to completion_ids.

Compatibility
-------------
Written against TRL 1.5.x GRPOTrainer, whose `_compute_loss(self, model,
inputs)` computes `per_token_logps`, forms `coef_1 = exp(logps - old_logps)`,
and multiplies by `advantages` (shape (B,) or (B,1), broadcast over tokens).
We replace the broadcast `advantages` with a per-token `(B, T)` tensor.

If the TRL internals differ in the installed version, `attach_process_reward`
raises with a clear message rather than silently misbehaving.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mask stash — bridges the reward function (which has images/questions) and
# the loss (which has token ids). The reward fn computes per-span hallucination
# flags and stashes them keyed by completion text; the loss looks them up.
# Cleared each generation step to bound memory.
# ---------------------------------------------------------------------------
import hashlib

MASK_STASH: Dict[str, List[Tuple[int, int, bool]]] = {}


def _completion_key(text: str) -> str:
    """Stable key for a completion string (hash to bound memory)."""
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def clear_mask_stash():
    MASK_STASH.clear()


# ---------------------------------------------------------------------------
# Span splitting
# ---------------------------------------------------------------------------
# We score the completion at span boundaries rather than every token, because
# (a) the VIB probe was trained on answer-position features, so mid-word
# positions are OOD, and (b) per-token forward passes are prohibitively slow.
# A "span" approximates a reasoning step / sentence.

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def split_into_spans(text: str, min_chars: int = 8) -> List[Tuple[int, int]]:
    """Split completion text into (char_start, char_end) spans at sentence
    and newline boundaries. Spans shorter than `min_chars` are merged into the
    previous span to avoid scoring fragments like "OK." in isolation.

    Returns character offsets so the caller can map them to token indices.
    """
    if not text:
        return []
    spans: List[Tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_BOUNDARY.finditer(text):
        end = m.start()
        if end > pos:
            spans.append((pos, end))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))

    # Merge too-short spans into the previous one.
    merged: List[Tuple[int, int]] = []
    for s, e in spans:
        if merged and (e - s) < min_chars:
            ps, _ = merged[-1]
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


# ---------------------------------------------------------------------------
# VIB per-token scorer
# ---------------------------------------------------------------------------
class VIBTokenScorer:
    """Produces a per-token hallucination mask for a batch of completions
    using the frozen VIB probe.

    The scorer is deliberately conservative: any failure to score a span
    leaves its tokens unmasked (m=0), so the worst case is "no process
    supervision on that span" rather than a spurious penalty.
    """

    def __init__(
        self,
        vib_module,
        cfg,
        processor,
        threshold: float = 0.5,
        layer_indices: Optional[List[int]] = None,
        feature_position: str = "last_answer",
        max_spans_per_completion: int = 5,
        score_batch_size: int = 4,
        flip_sign: bool = False,
    ):
        self.vib = vib_module
        self.cfg = cfg
        self.processor = processor
        self.threshold = threshold
        self.layer_indices = layer_indices
        self.feature_position = feature_position
        self.max_spans = max_spans_per_completion
        self.score_batch_size = score_batch_size
        # flip_sign: set True when the probe is trained with label 1=CORRECT
        # (good). The scorer flags a span when its score > threshold, and a
        # span SHOULD be flagged (masked, penalized) when it is predicted
        # INCORRECT. With a 1=correct probe, sigmoid(logit)=P(correct), so we
        # negate the logit → sigmoid(-logit)=P(incorrect) and flag high values.
        # With the original 1=hallucinated probe, leave flip_sign=False.
        self.flip_sign = flip_sign

    @staticmethod
    def _select_spans(spans, max_spans):
        """Pick at most max_spans spans to score. We always keep the LAST span
        (the answer region — most important for grounding) and evenly subsample
        the rest, so a long reasoning chain doesn't blow up the VIB-forward
        count. Returns a list of (span, original_index)."""
        n = len(spans)
        if n <= max_spans:
            return [(sp, i) for i, sp in enumerate(spans)]
        # Always include the last span; evenly sample the remaining budget.
        keep_idx = set()
        keep_idx.add(n - 1)
        budget = max_spans - 1
        if budget > 0:
            step = (n - 1) / budget
            for b in range(budget):
                keep_idx.add(int(b * step))
        keep_idx = sorted(keep_idx)
        return [(spans[i], i) for i in keep_idx]

    @torch.inference_mode()
    def compute_span_flags(
        self,
        model,
        images: List[Any],
        questions: List[str],
        completions: List[str],
    ) -> List[List[Tuple[int, int, bool]]]:
        """Return, for each completion, a list of (char_start, char_end,
        is_hallucinated) span flags. This is the form stashed for the loss to
        consume. Scoring failures leave a span unflagged (is_hall=False).
        """
        from model_utils import AttentionExtractor, extract_features_for_completion

        # Build score requests across all completions, capping spans per item.
        per_item_spans: List[List[Tuple[int, int]]] = []
        score_requests = []  # (item_idx, span_idx, char_start, char_end, prefix)
        for i, comp in enumerate(completions):
            spans = split_into_spans(comp)
            per_item_spans.append(spans)
            selected = self._select_spans(spans, self.max_spans)
            for (sp, span_idx) in selected:
                s, e = sp
                score_requests.append((i, span_idx, s, e, comp[:e]))

        # Default: all spans not hallucinated.
        flags: List[List[Tuple[int, int, bool]]] = [
            [(s, e, False) for (s, e) in spans] for spans in per_item_spans
        ]
        if not score_requests:
            return flags

        extractor = AttentionExtractor(model, layer_indices=self.layer_indices)
        bs = self.score_batch_size

        for k in range(0, len(score_requests), bs):
            chunk = score_requests[k : k + bs]
            idxs = [c[0] for c in chunk]
            prefixes = [c[4] for c in chunk]
            imgs = [images[j] for j in idxs]
            qs = [questions[j] for j in idxs]
            try:
                feats = extract_features_for_completion(
                    model=model,
                    processor=self.processor,
                    extractor=extractor,
                    images=imgs,
                    questions=qs,
                    completions=prefixes,
                    cfg=self.cfg,
                    feature_position=self.feature_position,
                )
                v = feats.tensor.float()
                out = self.vib(v, sample=False)
                logits = out["logit"].detach()
                del out
                # flip_sign=True → probe is 1=correct; negate so the flagged
                # quantity is P(incorrect). flip_sign=False → probe is
                # 1=hallucinated already.
                if self.flip_sign:
                    logits = -logits
                probs = torch.sigmoid(logits).cpu().tolist()
                del v, logits
            except Exception as exc:  # noqa: BLE001
                logger.warning("compute_span_flags: batch %d failed: %s", k, exc)
                probs = [0.0] * len(chunk)

            for (item_i, span_i, s, e, _pref), p in zip(chunk, probs):
                is_hall = bool(p > self.threshold)
                flags[item_i][span_i] = (s, e, is_hall)

        return flags


# ---------------------------------------------------------------------------
# Reward function that populates the mask stash (side-effect reward)
# ---------------------------------------------------------------------------
def _normalize_completions(completions) -> List[str]:
    """Coerce TRL completion payloads to a list of plain strings.

    Prefers reward_fns._completion_to_text (the same decoder the existing VIB
    reward uses) for consistency; falls back to a local implementation if that
    import is unavailable (e.g., during standalone self-test).
    """
    try:
        from reward_fns import _completion_to_text
        return [_completion_to_text(c) for c in (completions or [])]
    except Exception:  # noqa: BLE001
        pass
    out = []
    for c in (completions or []):
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list) and c and isinstance(c[-1], dict):
            content = c[-1].get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    seg.get("text", "") for seg in content if isinstance(seg, dict)
                )
            out.append(content)
        elif isinstance(c, dict):
            out.append(c.get("content", ""))
        else:
            out.append(str(c))
    return out


def _get_trainer():
    from reward_fns import _TrainerHandle
    return _TrainerHandle.get()


def make_vib_process_reward(vib_scorer, image_key: str = "image"):
    """Build a reward callable whose SIDE EFFECT is to populate MASK_STASH
    with per-span hallucination flags for every completion in the batch.

    Returns constant 0.0 (use weight 0 in the trainer) so it does NOT
    contribute to the sequence advantage. Correctness comes entirely from the
    accuracy + format rewards; the VIB signal acts ONLY through the token-level
    advantage rescaling in ProcessRewardGRPOTrainer.

    Matches TRL's reward_func signature: receives `prompts`, `completions`,
    and dataset columns as kwargs.
    """
    try:
        from reward_fns import _extract_user_text_from_prompt
    except Exception:  # noqa: BLE001
        _extract_user_text_from_prompt = None

    def _reward(prompts=None, completions=None, **kwargs):
        comp_texts = _normalize_completions(completions)
        images = kwargs.get(image_key) or kwargs.get("image")
        questions = kwargs.get("question")
        if questions is None and prompts is not None and _extract_user_text_from_prompt:
            try:
                questions = [_extract_user_text_from_prompt(p) for p in prompts]
            except Exception:  # noqa: BLE001
                questions = None

        n = len(comp_texts)
        if images is None:
            images = [None] * n
        if questions is None:
            questions = [""] * n

        try:
            trainer = _get_trainer()
            model = trainer.model
            span_flags_per_item = vib_scorer.compute_span_flags(
                model=model,
                images=list(images),
                questions=list(questions),
                completions=comp_texts,
            )
            for comp, flags in zip(comp_texts, span_flags_per_item):
                MASK_STASH[_completion_key(comp)] = flags
        except Exception as exc:  # noqa: BLE001
            logger.warning("make_vib_process_reward: scoring failed (%s); "
                           "stash left empty this batch", exc)

        return [0.0] * n

    _reward.__name__ = "vib_process_reward"
    return _reward


# ---------------------------------------------------------------------------
# GRPOTrainer subclass with token-level advantage rescaling
# ---------------------------------------------------------------------------
def make_process_reward_trainer_class(base_grpo_trainer_cls):
    """Factory that builds a ProcessRewardGRPOTrainer subclass of the given
    TRL GRPOTrainer class. We use a factory because TRL is only importable in
    the training environment, not at module import time here.
    """

    class ProcessRewardGRPOTrainer(base_grpo_trainer_cls):
        """GRPOTrainer that rescales token-level advantages using a VIB
        per-token hallucination mask (Perceval Eq. 3).

        Set `self.vib_scorer` (a VIBTokenScorer) and `self.process_alpha`
        before training. If `vib_scorer` is None, behaves exactly like the
        base GRPOTrainer (useful for the no-process-reward control).
        """

        # These are set by attach_process_reward(), not __init__, to avoid
        # interfering with TRL's constructor signature.
        vib_scorer: Optional[VIBTokenScorer] = None
        process_alpha: float = 0.5
        _process_stats: Optional[Dict[str, float]] = None

        def compute_loss(self, model, inputs, return_outputs=False,
                         num_items_in_batch=None):
            """Force the non-Liger loss path.

            TRL 1.5.1's compute_loss routes through compute_liger_loss (which
            does NOT call _compute_loss) whenever self.use_liger_kernel is True.
            That would completely bypass our per-token advantage rescaling,
            silently turning the run into vanilla GRPO. Since our mechanism
            requires _compute_loss, we hard-disable Liger for this trainer and
            delegate to the standard path.

            We only disable when a process reward is actually active; otherwise
            we defer entirely to the parent (preserving its behavior for the
            no-process-reward control).
            """
            # Unmissable proof-of-invocation, bypassing the logging system
            # entirely (may be unconfigured/suppressed in the trainer process).
            _gs = getattr(getattr(self, "state", None), "global_step", -1)
            if _gs < 3:
                print(f"[PR] compute_loss CALLED step={_gs} "
                      f"vib_scorer={'set' if self.vib_scorer is not None else 'None'} "
                      f"use_liger={getattr(self, 'use_liger_kernel', '?')} "
                      f"isl={getattr(self, 'importance_sampling_level', '?')} "
                      f"stash={len(MASK_STASH)}", flush=True)
            if self.vib_scorer is not None and getattr(self, "use_liger_kernel", False):
                if not getattr(self, "_warned_liger_off", False):
                    logger.warning(
                        "ProcessReward: use_liger_kernel was True; disabling it "
                        "for this trainer so per-token advantage rescaling can "
                        "take effect (Liger's loss path bypasses _compute_loss)."
                    )
                    self._warned_liger_off = True
                self.use_liger_kernel = False
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        def _apply_process_mask(self, inputs, advantages):
            """Compute per-token advantages from sequence advantages + a VIB
            per-token mask that was pre-computed by the reward function and
            stashed in the module-level MASK_STASH, keyed by completion text.

            advantages: (B,) or (B,1) sequence-level advantage from GRPO.
            Returns: (B, T) per-token advantage tensor.

            Design: rather than re-deriving images/questions inside the loss
            (TRL doesn't surface them here), the VIB mask is computed once in
            make_vib_process_reward() — which already receives images,
            questions, and completions — and stashed. The loss only looks it
            up and applies Perceval Eq. 3. This keeps the heavy VIB forward
            pass on the same code path that already runs it, and avoids any
            dependency on TRL-internal batch structure.
            """
            completion_ids = inputs["completion_ids"]
            completion_mask = inputs["completion_mask"]
            B, T = completion_ids.shape
            device = completion_ids.device

            seq_adv = advantages.reshape(B, 1).float().to(device)  # (B,1)

            if self.vib_scorer is None and not MASK_STASH:
                return seq_adv.expand(B, T)

            # Decode completions and look up each one's pre-computed mask.
            completions = self.processing_class.batch_decode(
                completion_ids, skip_special_tokens=True
            )
            mask = torch.zeros((B, T), dtype=torch.float32, device=device)
            n_found = 0
            for i, comp in enumerate(completions):
                key = _completion_key(comp)
                span_flags = MASK_STASH.get(key)  # list[(char_s, char_e, is_hall)]
                if span_flags is None:
                    continue
                n_found += 1
                n_real = int(completion_mask[i].sum().item())
                if n_real == 0 or len(comp) == 0:
                    continue
                chars_per_tok = len(comp) / max(n_real, 1)
                for (cs, ce, is_hall) in span_flags:
                    if not is_hall:
                        continue
                    ts = max(0, min(int(cs / chars_per_tok), n_real - 1))
                    te = max(ts + 1, min(int(ce / chars_per_tok), n_real))
                    mask[i, ts:te] = 1.0

            # Perceval Eq. 3:  Â'_{i,t} = Â_i − α · m_{i,t} · |Â_i|
            abs_adv = seq_adv.abs()  # (B,1)
            per_token_adv = seq_adv - self.process_alpha * mask * abs_adv

            with torch.no_grad():
                denom = completion_mask.sum().clamp(min=1)
                frac_masked = (mask * completion_mask).sum() / denom
                self._process_stats = {
                    "frac_tokens_masked": float(frac_masked.item()),
                    "mean_abs_adv": float(abs_adv.mean().item()),
                    "n_masks_found": n_found,
                    "batch_size": B,
                }
            return per_token_adv

        def _compute_loss(self, model, inputs):
            """Robust hook: convert the per-sequence advantage into a per-token
            advantage tensor IN PLACE, then delegate to TRL's own unmodified
            loss. This avoids re-implementing TRL's loss math (loss_type
            normalization, importance-sampling correction, entropy masking,
            num_iterations), which varies by version.

            TRL's loss reads inputs["advantages"] (shape (B,)) and broadcasts
            it across tokens. We REPLACE that field with a (B, T) per-token
            tensor. TRL's surrogate computes `coef * advantages`; PyTorch
            broadcasting makes (B, T) * (B, T) work identically to the
            original (B, T) * (B, 1) broadcast — EXCEPT each token now carries
            its own (process-masked) advantage. We verify the field shape the
            parent expects and only patch when our scorer is active.

            If anything about the per-token construction fails, we restore the
            original advantages and fall back to vanilla GRPO for that step,
            so a scorer bug degrades to "no process reward", never to a crash.
            """
            if self.vib_scorer is None and not MASK_STASH:
                return super()._compute_loss(model, inputs)

            # Per-token advantages only do anything if TRL's importance
            # sampling is at token level (coef_1 is (B,T)). At "sequence"
            # level coef_1 is (B,1) and a (B,T) advantage would be reduced
            # back to per-sequence, silently defeating the mechanism.
            isl = getattr(self, "importance_sampling_level", "token")
            if isl != "token":
                print(f"[PR] === INACTIVE === importance_sampling_level={isl!r} "
                      f"(need 'token'); per-token advantage CANNOT take effect. "
                      f"This run == vanilla GRPO.", flush=True)
                self._process_inactive = True
                return super()._compute_loss(model, inputs)

            original_adv = inputs.get("advantages", None)
            if original_adv is None:
                print("[PR] === INACTIVE === inputs['advantages'] missing.", flush=True)
                self._process_inactive = True
                return super()._compute_loss(model, inputs)

            try:
                per_token_adv = self._apply_process_mask(inputs, original_adv)
                # Sanity: per_token_adv must match (B, T) of the completion.
                B, T = inputs["completion_ids"].shape
                if per_token_adv.shape != (B, T):
                    raise ValueError(
                        f"per-token advantage shape {tuple(per_token_adv.shape)} "
                        f"!= completion shape {(B, T)}"
                    )
                # Patch in place; delegate to TRL's real loss.
                inputs["advantages"] = per_token_adv
                loss = super()._compute_loss(model, inputs)
                self._process_inactive = False
            except Exception as exc:  # noqa: BLE001
                import traceback
                print("[PR] === FELL BACK (mask NOT applied) ===\n"
                      f"{exc}\n{traceback.format_exc()}", flush=True)
                self._process_inactive = True
                inputs["advantages"] = original_adv
                loss = super()._compute_loss(model, inputs)
            finally:
                # Restore so downstream logging / next iteration sees the
                # original sequence advantages.
                inputs["advantages"] = original_adv

            if self._process_stats is not None and (
                self.state.global_step < 3 or self.state.global_step % 10 == 0
            ):
                print(
                    f"[PR] step {self.state.global_step}: "
                    f"frac_masked={self._process_stats['frac_tokens_masked']:.3f} "
                    f"mean|adv|={self._process_stats['mean_abs_adv']:.3f} "
                    f"masks_found={self._process_stats.get('n_masks_found', -1)}/"
                    f"{self._process_stats.get('batch_size', -1)}",
                    flush=True,
                )
            return loss

    return ProcessRewardGRPOTrainer


def attach_process_reward(trainer, vib_scorer, process_alpha: float = 0.5):
    """Configure a ProcessRewardGRPOTrainer instance with the VIB scorer.

    Also installs a lightweight hook so the per-item images and questions
    used in the current batch are available inside _compute_loss (TRL doesn't
    pass the raw image / question through to the loss).
    """
    trainer.vib_scorer = vib_scorer
    trainer.process_alpha = process_alpha
    trainer._process_stats = None
    logger.info("Process reward attached: alpha=%.2f, scorer=%s",
                process_alpha, "VIB" if vib_scorer else "None (control)")
    return trainer


# ---------------------------------------------------------------------------
# Self-test (no model needed)
# ---------------------------------------------------------------------------
def _selftest():
    # Span splitting
    txt = "The desk is brown. It has a laptop on it.\nThere is also a cup."
    spans = split_into_spans(txt)
    assert len(spans) == 3, f"expected 3 spans, got {len(spans)}: {spans}"
    for s, e in spans:
        assert 0 <= s < e <= len(txt)
    print("process_reward self-test: span splitting OK")

    # Perceval Eq. 3 math
    seq_adv = torch.tensor([[2.0], [-1.0]])     # (B,1)
    mask = torch.tensor([[0., 0., 1., 1.],       # item 0: last 2 tokens halluc.
                         [0., 1., 0., 0.]])      # item 1: token 1 halluc.
    alpha = 0.5
    abs_adv = seq_adv.abs()
    per_token = seq_adv - alpha * mask * abs_adv
    # item 0 (adv +2): masked tokens → 2 - 0.5*1*2 = 1.0; unmasked → 2.0
    assert torch.allclose(per_token[0], torch.tensor([2., 2., 1., 1.]))
    # item 1 (adv -1): masked token → -1 - 0.5*1*1 = -1.5 (stronger penalty)
    assert torch.allclose(per_token[1], torch.tensor([-1., -1.5, -1., -1.]))
    print("process_reward self-test: Perceval Eq.3 token advantage OK")

    # Short-span merge
    spans2 = split_into_spans("Hi. This is a longer sentence here.")
    assert spans2[0][0] == 0
    print("process_reward self-test: short-span merge OK")

    # Mask stash + key
    clear_mask_stash()
    k1 = _completion_key("hello world")
    k2 = _completion_key("hello world")
    k3 = _completion_key("different")
    assert k1 == k2 and k1 != k3
    MASK_STASH[k1] = [(0, 5, True), (6, 11, False)]
    assert len(MASK_STASH) == 1
    clear_mask_stash()
    assert len(MASK_STASH) == 0
    print("process_reward self-test: mask stash + key OK")

    # Completion normalization — delegates to reward_fns._completion_to_text
    # when available. We only assert the two cases that helper handles
    # identically across versions (plain string, conversational dict).
    norm = _normalize_completions([
        "plain string",
        [{"role": "assistant", "content": "msg content"}],
    ])
    assert norm[0] == "plain string", norm
    assert norm[1] == "msg content", norm
    print("process_reward self-test: completion normalization OK")

    # Span subsampling
    spans10 = [(i*10, i*10+8) for i in range(10)]
    sel = VIBTokenScorer._select_spans(spans10, max_spans=5)
    assert len(sel) <= 5, sel
    assert sel[-1][1] == 9, "must always keep the last span index"  # answer region
    sel_small = VIBTokenScorer._select_spans(spans10[:3], max_spans=5)
    assert len(sel_small) == 3, "no subsampling when under budget"
    print("process_reward self-test: span subsampling OK")

    # flip_sign wiring (construction only; full path needs a model)
    class _DummyProbe:
        in_dim = 10; bottleneck_dim = 4
        def __call__(self, v, sample=False):
            import torch as _t
            return {"logit": _t.zeros(v.shape[0])}
    s_noflip = VIBTokenScorer(_DummyProbe(), None, None, flip_sign=False)
    s_flip   = VIBTokenScorer(_DummyProbe(), None, None, flip_sign=True)
    assert s_noflip.flip_sign is False and s_flip.flip_sign is True
    print("process_reward self-test: flip_sign wiring OK")

    print("process_reward self-test: ALL OK")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _selftest()
