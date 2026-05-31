"""
grpo_runner.py — unified RL trainer launcher.

One entry point, four methods, perfect hyperparameter parity across baselines.
This is essential: subtle differences in batch size, KL coeff, or LR between
"ours" and "vanilla GRPO" silently bias the comparison. By routing through one
function we eliminate that drift.

Methods:
  - "vanilla_grpo"   : TRL GRPOTrainer + accuracy + format
  - "papo"           : TRL PAPOTrainer (built-in implicit perception loss)
  - "vision_sr1"     : TRL GRPOTrainer + accuracy + format + SR1 visual reward
  - "vib"            : TRL GRPOTrainer + accuracy + format + VIB grounding reward

The actual TRL Trainer creation is wrapped in `_build_trainer` so a single
`run_grpo()` call produces a checkpoint folder per method. Reward functions
are wired through `reward_fns.TrainerHandle` so they can post-hoc forward the
model to compute their reward.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Method enum (string-typed for simplicity; checked at entry).
METHODS = ("vanilla_grpo", "papo", "vision_sr1", "vib", "vib_process", "sft")


# ---------------------------------------------------------------------------
# Dataset adapter — TRL VLM datasets need a specific shape
# ---------------------------------------------------------------------------
def to_trl_vlm_dataset(items: List[Dict[str, Any]], system_prompt: str):
    """
    Convert items to TRL's expected conversational VLM format for GRPO training.

    Important: every message's `content` is a *list* (even system text), since
    pyarrow refuses to mix list and string types in the same column when
    `Dataset.from_list` infers a schema.
    """
    from datasets import Dataset
    rows = []
    for it in items:
        rows.append({
            "prompt": [
                {"role": "system",
                 "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user",
                 "content": [
                    {"type": "image"},
                    {"type": "text", "text": it["question"]},
                 ]},
            ],
            "image": it["image"],
            "answer": str(it.get("answer", "")),
        })
    return Dataset.from_list(rows)


def to_trl_vlm_sft_dataset(items: List[Dict[str, Any]], system_prompt: str):
    """
    VLM-SFT adapter: produces the `messages` format TRL's SFTTrainer expects,
    with the assistant turn included so the trainer has a target to learn.

    SFTTrainer's VLM path requires either:
      (a) a `messages` column with the full conversation, OR
      (b) prompt+completion columns both in conversational format.

    We use (a). The image lives in a separate `image` column (TRL inserts it
    into the user turn when applying the chat template).
    """
    from datasets import Dataset
    rows = []
    for it in items:
        ans = str(it.get("answer", "")).strip()
        # Wrap the gold answer in <answer> tags so the SFT signal teaches the
        # same output format the GRPO baselines/our method are evaluated on.
        completion_text = f"<answer>{ans}</answer>"
        rows.append({
            "messages": [
                {"role": "system",
                 "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user",
                 "content": [
                    {"type": "image"},
                    {"type": "text", "text": it["question"]},
                 ]},
                {"role": "assistant",
                 "content": [{"type": "text", "text": completion_text}]},
            ],
            "image": it["image"],
        })
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# System prompts per method
# ---------------------------------------------------------------------------
VANILLA_SYSTEM = (
    "You are a careful assistant. Reason step by step inside <think>...</think> "
    "tags, then put your final answer inside <answer>...</answer> tags."
)

VISIONSR1_SYSTEM = (
    "You are a careful vision-language assistant. First, describe ALL relevant "
    "visual evidence inside <visual_reasoning>...</visual_reasoning> tags so "
    "completely that the question could be answered from your description "
    "alone. Then reason inside <think>...</think> tags. Finally, give the "
    "answer inside <answer>...</answer> tags."
)


# ---------------------------------------------------------------------------
# Build trainer
# ---------------------------------------------------------------------------
def _grpo_config(cfg, output_dir: str, reward_weights: Optional[List[float]] = None):
    """Build a GRPOConfig defensively — TRL has been deprecating params across
    versions (e.g. `max_prompt_length` was removed in TRL 1.x; `reward_weights`
    moved from GRPOTrainer to GRPOConfig in TRL 1.x). We introspect the
    constructor signature and only pass kwargs the installed version accepts."""
    import inspect
    from trl import GRPOConfig

    accepted = set(inspect.signature(GRPOConfig.__init__).parameters)

    # Required core kwargs (these have been stable for many TRL versions)
    kwargs: Dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": cfg.grpo.learning_rate,
        "per_device_train_batch_size": cfg.grpo.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.grpo.gradient_accumulation_steps,
        "num_generations": cfg.grpo.num_generations,
        "max_steps": cfg.grpo.num_train_steps,
        "save_steps": cfg.grpo.save_steps,
        "logging_steps": cfg.grpo.logging_steps,
        "warmup_steps": cfg.grpo.warmup_steps,
        "max_grad_norm": cfg.grpo.max_grad_norm,
        "temperature": cfg.grpo.temperature,
        "top_p": cfg.grpo.top_p,
        "beta": cfg.grpo.beta_kl,
        "seed": cfg.grpo.seed,
        "bf16": (cfg.model.dtype == "bfloat16"),
        "fp16": (cfg.model.dtype == "float16"),
        "report_to": "none",
        "remove_unused_columns": False,
    }

    # Optional kwargs — pass only if accepted by this TRL version.
    optional: Dict[str, Any] = {
        "max_prompt_length": cfg.data.max_prompt_length,
        "max_completion_length": cfg.data.max_completion_length,
        "log_completions": True,
        "use_vllm": cfg.grpo.use_vllm,
        "vllm_mode": cfg.grpo.vllm_mode if cfg.grpo.use_vllm else None,
        "reward_weights": reward_weights,    # TRL 1.x routes here
    }
    skipped = []
    for k, v in optional.items():
        if k in accepted and v is not None:
            kwargs[k] = v
        elif v is not None:
            skipped.append(k)
    if skipped:
        logger.info("GRPOConfig: skipping unsupported kwargs in this TRL version: %s",
                    skipped)
    return GRPOConfig(**kwargs)


def _papo_config(cfg, output_dir: str, reward_weights: Optional[List[float]] = None):
    """PAPO extends GRPOConfig with implicit perception loss settings."""
    try:
        from trl import PAPOConfig
    except ImportError as e:
        raise ImportError(
            "TRL >= 1.0 with PAPOTrainer required. "
            "pip install --upgrade trl"
        ) from e
    base = _grpo_config(cfg, output_dir, reward_weights=reward_weights)
    return PAPOConfig(
        **{k: v for k, v in asdict(base).items() if not k.startswith("_")},
        kl_perception_weight=cfg.papo.perception_loss_weight,
        double_entropy_weight=cfg.papo.double_entropy_weight,
        image_mask_ratio=cfg.papo.mask_ratio,
    )


def _build_lora_model(cfg, init_adapter_path: Optional[str] = None):
    """Load a fresh QLoRA-wrapped Qwen2.5-VL for training.

    If init_adapter_path is set, the LoRA weights are initialized from
    that adapter (typically a prior SFT checkpoint) rather than random.
    The adapter's saved LoRA configuration takes precedence over cfg
    (r, alpha, target_modules inherited from the saved adapter).
    """
    from model_utils import load_vlm
    return load_vlm(cfg, for_training=True,
                    init_adapter_path=init_adapter_path)


# ---------------------------------------------------------------------------
# Reward function builders by method
# ---------------------------------------------------------------------------
def _build_rewards(method: str, cfg, vib_module=None):
    """Return (reward_funcs, reward_weights, system_prompt)."""
    from reward_fns import (
        make_accuracy_reward,
        make_format_reward,
        make_vib_grounding_reward,
        make_visionsr1_visual_reward,
    )

    if method == "vanilla_grpo":
        return (
            [make_accuracy_reward(answer_key="answer"),
             make_format_reward(require_visual=False,
                                require_think=True,
                                require_answer=True)],
            [cfg.grpo.beta_accuracy, cfg.grpo.gamma_format],
            VANILLA_SYSTEM,
        )

    if method == "papo":
        # PAPO computes the perception KL loss internally. We still keep the
        # outcome reward identical to vanilla GRPO so the comparison is clean.
        return (
            [make_accuracy_reward(answer_key="answer"),
             make_format_reward(require_visual=False,
                                require_think=True,
                                require_answer=True)],
            [cfg.grpo.beta_accuracy, cfg.grpo.gamma_format],
            VANILLA_SYSTEM,
        )

    if method == "vision_sr1":
        # Reward-weight ordering note: accuracy uses cfg.grpo.beta_accuracy
        # (same as vanilla GRPO / OURS) so the SR1-vs-vanilla contrast is
        # cleanly attributable to the SR1 visual term, not a weight drift on
        # the shared accuracy term.
        return (
            [make_accuracy_reward(answer_key="answer"),
             make_format_reward(require_visual=True,
                                require_think=True,
                                require_answer=True),
             make_visionsr1_visual_reward(cfg.sr1, answer_key="answer")],
            [cfg.grpo.beta_accuracy,
             cfg.grpo.gamma_format,
             cfg.sr1.visual_reward_weight],
            VISIONSR1_SYSTEM,
        )

    if method == "vib":
        if vib_module is None:
            raise ValueError("vib method requires vib_module")
        return (
            [make_accuracy_reward(answer_key="answer"),
             make_format_reward(require_visual=False,
                                require_think=True,
                                require_answer=True),
             make_vib_grounding_reward(
                 vib_module=vib_module,
                 cfg=cfg,
                 image_key="image",
                 feature_position=cfg.vib.feature_position,
                 layer_indices=cfg.vib.use_layers,
                 reward_extraction=cfg.vib.reward_extraction,
             )],
            [cfg.grpo.beta_accuracy,
             cfg.grpo.gamma_format,
             cfg.grpo.alpha_grounding],
            VANILLA_SYSTEM,
        )

    if method == "vib_process":
        # Experiment 1: per-token VIB process reward (Perceval-style).
        # Accuracy + format drive the sequence advantage (correctness).
        # The VIB process reward returns constant 0.0 (weight 0) and only
        # populates the mask stash; the ProcessRewardGRPOTrainer applies the
        # mask to gate per-token advantages. So VIB never contributes to the
        # reward magnitude — it only suppresses learning on ungrounded spans.
        if vib_module is None:
            raise ValueError("vib_process method requires vib_module")
        from process_reward import VIBTokenScorer, make_vib_process_reward
        scorer = VIBTokenScorer(
            vib_module=vib_module,
            cfg=cfg,
            processor=None,   # set after processor is built (see run_grpo)
            threshold=getattr(cfg.vib, "process_threshold", 0.5),
            layer_indices=cfg.vib.use_layers,
            feature_position=cfg.vib.feature_position,
            flip_sign=getattr(cfg.vib, "process_flip_sign", False),
        )
        # Stash the scorer on the cfg object so run_grpo can (a) finish wiring
        # the processor into it and (b) attach it to the trainer. This avoids
        # threading another return value through _build_rewards.
        cfg._process_scorer = scorer
        return (
            [make_accuracy_reward(answer_key="answer"),
             make_format_reward(require_visual=False,
                                require_think=True,
                                require_answer=True),
             make_vib_process_reward(scorer, image_key="image")],
            [cfg.grpo.beta_accuracy,
             cfg.grpo.gamma_format,
             0.0],   # process reward has ZERO weight — side-effect only
            VANILLA_SYSTEM,
        )

    raise ValueError(f"unknown method: {method}; expected one of {METHODS}")


# ---------------------------------------------------------------------------
# SFT path — one of our baselines (B1)
# ---------------------------------------------------------------------------
def run_sft(cfg, train_items: List[Dict[str, Any]], output_dir: str,
            num_epochs: int = 1):
    """Brief SFT on the same data — isolates 'more data' from 'RL'."""
    from trl import SFTTrainer, SFTConfig
    model, processor = _build_lora_model(cfg)
    # Use the VLM-SFT adapter (messages format), NOT to_trl_vlm_dataset which
    # is for GRPO (prompt-only format with separate `answer` column).
    train_ds = to_trl_vlm_sft_dataset(train_items, system_prompt=VANILLA_SYSTEM)
    sft_cfg = SFTConfig(
        output_dir=output_dir,
        learning_rate=cfg.grpo.learning_rate,
        per_device_train_batch_size=cfg.grpo.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.grpo.gradient_accumulation_steps,
        num_train_epochs=num_epochs,
        save_steps=cfg.grpo.save_steps,
        logging_steps=cfg.grpo.logging_steps,
        bf16=(cfg.model.dtype == "bfloat16"),
        fp16=(cfg.model.dtype == "float16"),
        # CRITICAL for VLM SFT: max_length=None prevents truncation of the
        # image tokens that the processor inlines into the input sequence.
        # See TRL VLM SFT docs.
        max_length=None,
        report_to="none",
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},  # auto-True for VLMs anyway
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return output_dir


# ---------------------------------------------------------------------------
# Main GRPO/PAPO entry point
# ---------------------------------------------------------------------------
def run_grpo(
    method: str,
    cfg,
    train_items: List[Dict[str, Any]],
    output_dir: str,
    vib_module=None,
    seed: Optional[int] = None,
    init_adapter_path: Optional[str] = None,
    resume_from_checkpoint: Optional[str] = None,
) -> str:
    """
    Run one method's training. Returns the output_dir path containing the
    final adapter weights and JSON training logs.

    method: one of METHODS ({"vanilla_grpo", "papo", "vision_sr1", "vib", "sft"})

    init_adapter_path: optional path to a saved PEFT adapter (typically
        from prior SFT training). When set, GRPO warm-starts from these
        LoRA weights instead of random initialization. Use case: prior
        SFT teaches format compliance (<think>/<answer> tags), giving
        the reward functions a properly-formatted policy from step 0.

    resume_from_checkpoint: optional path to a TRL checkpoint directory
        (e.g. .../checkpoint-50). When set, trainer.train() picks up from
        that step with optimizer + scheduler + LR state restored. Used to
        recover from OOM / crashes without losing the trained progress.
        Mutually informative with init_adapter_path: when resuming, the
        init adapter is loaded but the resume_from_checkpoint state then
        overrides the LoRA weights from step 50 (or wherever).
    """
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}'; expected one of {METHODS}")

    if seed is not None:
        cfg.grpo.seed = seed

    os.makedirs(output_dir, exist_ok=True)
    # Snapshot config alongside results for reproducibility.
    with open(os.path.join(output_dir, "run_config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2, default=str)
    with open(os.path.join(output_dir, "method.txt"), "w") as f:
        f.write(method + "\n")
    if init_adapter_path is not None:
        with open(os.path.join(output_dir, "init_adapter.txt"), "w") as f:
            f.write(init_adapter_path + "\n")

    if method == "sft":
        return run_sft(cfg, train_items, output_dir)

    # ---- Build model + processor ----
    model, processor = _build_lora_model(cfg, init_adapter_path=init_adapter_path)

    # ---- Build dataset ----
    rewards, weights, system_prompt = _build_rewards(
        method=method, cfg=cfg, vib_module=vib_module
    )
    train_ds = to_trl_vlm_dataset(train_items, system_prompt=system_prompt)

    # ---- Build trainer ----
    if method == "papo":
        from trl import PAPOTrainer
        train_cfg = _papo_config(cfg, output_dir, reward_weights=weights)
        trainer_kwargs = {
            "model": model,
            "args": train_cfg,
            "reward_funcs": rewards,
            "train_dataset": train_ds,
            "processing_class": processor,
        }
        # reward_weights routing: TRL ≥ 1.x puts it in config, older TRL on trainer
        import inspect as _inspect
        if "reward_weights" in _inspect.signature(PAPOTrainer.__init__).parameters:
            trainer_kwargs["reward_weights"] = weights
        trainer = PAPOTrainer(**trainer_kwargs)
    else:
        from trl import GRPOTrainer
        train_cfg = _grpo_config(cfg, output_dir, reward_weights=weights)
        trainer_kwargs = {
            "model": model,
            "args": train_cfg,
            "reward_funcs": rewards,
            "train_dataset": train_ds,
            "processing_class": processor,
        }
        import inspect as _inspect

        if method == "vib_process":
            # Build the GRPOTrainer subclass that applies per-token advantage
            # rescaling (Perceval Eq. 3) using the VIB mask stash.
            from process_reward import (
                make_process_reward_trainer_class,
                attach_process_reward,
            )
            TrainerCls = make_process_reward_trainer_class(GRPOTrainer)
            if "reward_weights" in _inspect.signature(GRPOTrainer.__init__).parameters:
                trainer_kwargs["reward_weights"] = weights
            trainer = TrainerCls(**trainer_kwargs)

            # Finish wiring the scorer: it needs the processor (built above),
            # which wasn't available when _build_rewards created it.
            scorer = getattr(cfg, "_process_scorer", None)
            if scorer is None:
                raise RuntimeError(
                    "vib_process: cfg._process_scorer missing; _build_rewards "
                    "should have set it"
                )
            scorer.processor = processor
            attach_process_reward(
                trainer,
                vib_scorer=scorer,
                process_alpha=getattr(cfg.grpo, "process_alpha", 0.5),
            )
        else:
            if "reward_weights" in _inspect.signature(GRPOTrainer.__init__).parameters:
                trainer_kwargs["reward_weights"] = weights
            trainer = GRPOTrainer(**trainer_kwargs)

    # ---- Wire trainer to reward callables (VIB/SR1 read it from a global) ----
    from reward_fns import _TrainerHandle
    _TrainerHandle.set(trainer)

    try:
        if resume_from_checkpoint:
            logger.info("Resuming GRPO from checkpoint: %s",
                        resume_from_checkpoint)
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
        trainer.save_model(output_dir)
    finally:
        _TrainerHandle.clear()

    return output_dir


# ---------------------------------------------------------------------------
# Self-test (no model needed)
# ---------------------------------------------------------------------------
def _selftest():
    # Verify enum + dataset adapter shape contract
    try:
        from datasets import Dataset
        from PIL import Image
    except ImportError:
        print("grpo_runner self-test: datasets/PIL not installed, skipping shape test",
              flush=True)
        return
    img = Image.new("RGB", (8, 8), color=(0, 0, 0))
    items = [
        {"image": img, "image_id": "1", "question": "Q1?", "answer": "a1"},
        {"image": img, "image_id": "2", "question": "Q2?", "answer": "a2"},
    ]
    ds = to_trl_vlm_dataset(items, system_prompt=VANILLA_SYSTEM)
    assert len(ds) == 2
    row = ds[0]
    assert "prompt" in row and "image" in row and "answer" in row
    assert isinstance(row["prompt"], list) and len(row["prompt"]) == 2
    assert row["prompt"][0]["role"] == "system"
    assert row["prompt"][1]["role"] == "user"
    user_content = row["prompt"][1]["content"]
    assert any(c["type"] == "image" for c in user_content)
    assert any(c["type"] == "text" for c in user_content)
    print("grpo_runner self-test: GRPO dataset adapter shape OK", flush=True)

    # SFT adapter — different schema (`messages` not `prompt`/`answer`)
    sft_ds = to_trl_vlm_sft_dataset(items, system_prompt=VANILLA_SYSTEM)
    assert len(sft_ds) == 2
    sft_row = sft_ds[0]
    assert "messages" in sft_row and "image" in sft_row
    msgs = sft_row["messages"]
    assert len(msgs) == 3 and [m["role"] for m in msgs] == ["system", "user", "assistant"]
    # Assistant turn must have non-empty content (the SFT target)
    asst = msgs[2]["content"]
    assert any(c["type"] == "text" and c["text"] for c in asst)
    print("grpo_runner self-test: SFT dataset adapter shape OK", flush=True)

    # Verify METHODS contract — _build_rewards rejects unknown
    class _FakeCfg:
        class grpo:
            beta_accuracy = 1.0
            gamma_format = 0.2
            alpha_grounding = 0.5
        class sr1:
            answer_reward_weight = 1.0
            visual_reward_weight = 1.0
        class vib:
            feature_position = "last_answer"
            use_layers = None
    try:
        _build_rewards("garbage", _FakeCfg(), None)
        raise AssertionError("should have raised on unknown method")
    except ValueError:
        pass
    print("grpo_runner self-test: unknown-method rejection OK", flush=True)


if __name__ == "__main__":
    _selftest()
