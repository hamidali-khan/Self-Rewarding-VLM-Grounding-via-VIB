"""
config.py — single source of truth for the VIB-Self-Reward GRPO project.

Design principle: switching between SMALL_LOOP (3B + subsets) and FULL_RUN
(7B + full data) is a one-line flip. No other file should hardcode model IDs,
dataset sizes, or hyperparameters that differ between regimes.

Two RunConfigs are exposed:
  - SMALL_LOOP : Qwen2.5-VL-3B-Instruct + ~2k GRPO + ~3k POPE + 50-80 steps
  - FULL_RUN   : Qwen2.5-VL-7B-Instruct + full splits + 200 steps

The notebook reads CFG = SMALL_LOOP at the top.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


# ---------------------------------------------------------------------------
# Paths — Colab-aware, override-friendly
# ---------------------------------------------------------------------------
# Default to a Drive mount; override with PROJECT_ROOT env var for local/CI runs.
DEFAULT_PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/content/drive/MyDrive/vib_grpo_project",
)


@dataclass
class Paths:
    project_root: str = DEFAULT_PROJECT_ROOT

    @property
    def data_cache(self) -> str:
        return os.path.join(self.project_root, "data_cache")

    @property
    def checkpoints(self) -> str:
        return os.path.join(self.project_root, "checkpoints")

    @property
    def results(self) -> str:
        return os.path.join(self.project_root, "results")

    @property
    def attention_features(self) -> str:
        # Cached pre-projection per-head attention outputs for VIB training.
        return os.path.join(self.data_cache, "attention_features")

    @property
    def vib_checkpoint(self) -> str:
        return os.path.join(self.checkpoints, "vib_module.pt")

    def ensure(self) -> None:
        for p in (self.data_cache, self.checkpoints, self.results,
                  self.attention_features):
            os.makedirs(p, exist_ok=True)


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    dtype: str = "bfloat16"            # "bfloat16" on A100; "float16" on T4
    use_qlora: bool = True             # 4-bit base + LoRA adapters
    # Flash-Attention-2 has known interface-drift issues with Qwen2.5-VL on
    # transformers >= 4.53 (the vision tower's flash path can resolve to a
    # None callable). SDPA is the safe default on A100; flip to True only
    # when you've verified flash-attn imports cleanly in your environment.
    use_flash_attn: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Qwen2.5-VL LoRA targets — q_proj/v_proj is TRL's documented default.
    # We add k_proj/o_proj for slightly stronger adapters at modest extra cost.
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    # Number of layers / hidden / heads — auto-detected at load time, but we
    # store sensible defaults for shape sanity checks.
    expected_num_layers: int = 36     # Qwen2.5-VL-3B has 36 decoder layers
    expected_num_heads: int = 16      # 16 attention heads at hidden=2048
    expected_head_dim: int = 128


# ---------------------------------------------------------------------------
# Dataset config
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    # ---- POPE (for VIB training & POPE eval) ----
    pope_subset: str = "popular"       # popular | random | adversarial | all
    pope_train_n: int = 2400           # ~80% of POPE-popular
    pope_val_n: int = 600              # ~20%, image-disjoint
    pope_eval_n: int = 3000            # full POPE-popular for final eval

    # ---- VIB training data expansion (Phase 2B) ----
    # When non-empty, build_pope_for_vib combines multiple POPE subsets to
    # train a probe that's robust to question construction variation.
    # Phase 2A used ["popular"] only; v6 onward uses all three.
    # Image-disjoint splits are still enforced across the combined pool.
    vib_pope_subsets: List[str] = field(
        default_factory=lambda: ["popular"]  # set to ["popular","random","adversarial"] for v6+
    )

    # ---- GRPO training mix ----
    grpo_train_n: int = 2000           # small loop
    grpo_domain_mix: Dict[str, float] = field(
        default_factory=lambda: {"math": 0.30, "science": 0.30, "general": 0.40}
    )
    # If True, the "general" slot in grpo_domain_mix loads POPE-popular
    # train items (image-disjoint from POPE eval and vib_pope_subsets) instead
    # of A-OKVQA. This puts the probe in-distribution for ~40% of GRPO training.
    grpo_use_pope_for_general: bool = False  # set True for v6+

    # ---- Eval subsets ----
    chair_eval_n: int = 200
    mathvista_eval_split: str = "testmini"   # 1000 samples
    mmstar_eval_n: int = 500
    visualprocessbench_eval_n: int = 200

    # ---- Tokenization / vision ----
    max_prompt_length: int = 1024
    max_completion_length: int = 1024
    image_max_pixels: int = 1280 * 28 * 28   # Qwen2.5-VL recommended ceiling

    # Random seed for all subsetting and splits (image-disjoint splits enforced
    # in data_utils.py; this seed is what gives reproducibility).
    split_seed: int = 42


# ---------------------------------------------------------------------------
# VIB module config
# ---------------------------------------------------------------------------
@dataclass
class VIBConfig:
    # Encoder MLP dims (matches VIB-Probe Appendix B.2 with adjustments
    # for 3B's smaller head_dim=128 vs 7B's 128 — same dim, no change needed).
    encoder_dims: List[int] = field(
        default_factory=lambda: [1024, 512, 256]
    )
    bottleneck_dim: int = 256
    use_residual: bool = True
    activation: str = "gelu"
    layer_norm: bool = True

    # Optimization (paper defaults).
    lr: float = 2e-5
    weight_decay: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 10
    beta_max: float = 3e-4              # KL Lagrangian, with linear warm-up
    beta_warmup_steps: int = 200

    # Which layers to use for feature extraction. None = all.
    # VIB-Probe Table 5 shows mid-deep layers (9-24) carry the strongest signal
    # on LLaVA-7B; we will validate the same on Qwen2.5-VL-3B in §7 ablations.
    use_layers: Optional[List[int]] = None

    # Token position to extract features at.
    # "answer_end" = last token of </answer> close tag. DEFAULT.
    #   Phase 1 diagnostic D3 (see results/phase1/d3_feature_position.json)
    #   showed Cohen's-d=0.94 separation between correct and incorrect
    #   POPE rollouts at this position vs only 0.58 at last_answer. The
    #   probe was trained on POPE single-token "yes"/"no" responses where
    #   last_answer == the answer token; at inference on multi-token CoT
    #   rollouts the model often emits content after </answer>, so
    #   last_answer points past the answer commitment moment. answer_end
    #   pins to the closing tag itself, which preserves discrimination.
    # "last_answer" = last non-pad token of sequence (default).
    # "eos" = the EOS token.
    feature_position: str = "answer_end"

    # Reward extraction method — how to map probe output to scalar reward.
    # "sigmoid"           : g = 1 − sigmoid(logit). Original; saturates on OOD.
    # "group_normalized"  : within each GRPO group, z-score the signed logit
    #                       then sigmoid. Guarantees within-group variance even
    #                       when raw logits are saturated. See Phase 2B design.
    reward_extraction: str = "sigmoid"

    # Experiment 1: per-span hallucination decision threshold for the
    # process-reward token mask. A span with P(hallucinated) > threshold is
    # flagged and its tokens get the advantage penalty.
    process_threshold: float = 0.5

    # Experiment 2: set True when the process-reward probe is trained with
    # label 1=CORRECT (the reasoning correctness probe). The scorer negates
    # the logit so it flags predicted-INCORRECT spans for penalty. Leave
    # False for the original 1=hallucinated probe.
    process_flip_sign: bool = False


# ---------------------------------------------------------------------------
# GRPO config
# ---------------------------------------------------------------------------
@dataclass
class GRPOTrainConfig:
    output_dir_name: str = "grpo_run"          # nested under results/
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 1       # GRPO multiplies by num_generations
    gradient_accumulation_steps: int = 4
    num_generations: int = 4                   # rollouts per prompt (group size)
    num_train_steps: int = 90                  # SMALL LOOP — bumped to 200 for full
                                                # 90 chosen to escape format-reward dominance
                                                # observed at 30 steps in mid-loop run
    save_steps: int = 10                       # Drive checkpoints every 10 steps
    logging_steps: int = 1
    warmup_steps: int = 5
    max_grad_norm: float = 1.0
    temperature: float = 1.0                   # GRPO/Vision-SR1 standard
    top_p: float = 1.0
    beta_kl: float = 0.04                      # KL to reference; TRL default 0.04
    seed: int = 0                              # we run 2 seeds: 0, 1

    # Reward weighting: r = α*g + β*r_acc + γ*r_format
    alpha_grounding: float = 0.5
    beta_accuracy: float = 1.0
    gamma_format: float = 0.2

    # Experiment 1: per-token VIB process reward (Perceval Eq. 3).
    # Â'_{i,t} = Â_i − process_alpha · m_{i,t} · |Â_i|
    # Controls how strongly ungrounded spans are down-weighted in the advantage.
    process_alpha: float = 0.5

    # Whether to use vLLM colocate. Set False on first run if 40 GB tight.
    use_vllm: bool = False                     # SAFE default for 40 GB A100
    vllm_mode: str = "colocate"


@dataclass
class PAPOConfig:
    """Hyperparameters specific to PAPO baseline (TRL has built-in PAPOTrainer)."""
    perception_loss_weight: float = 0.02       # KL_prcp coefficient (PAPO paper)
    double_entropy_weight: float = 0.001       # Double Entropy regularizer
    mask_ratio: float = 0.6                    # patch-mask fraction for I_mask


@dataclass
class VisionSR1Config:
    """Hyperparameters for Vision-SR1 baseline (we implement the dual-pass)."""
    visual_reward_weight: float = 1.0          # λ_visual in SR1 paper
    answer_reward_weight: float = 1.0          # λ_ans
    # Format markers per Vision-SR1 paper §2.2.
    visual_open_tag: str = "<visual_reasoning>"
    visual_close_tag: str = "</visual_reasoning>"
    think_open_tag: str = "<think>"
    think_close_tag: str = "</think>"
    answer_open_tag: str = "<answer>"
    answer_close_tag: str = "</answer>"


# ---------------------------------------------------------------------------
# Eval config
# ---------------------------------------------------------------------------
@dataclass
class EvalConfig:
    bootstrap_n: int = 1000
    bootstrap_ci: float = 0.95
    eval_batch_size: int = 4              # inference batch size for eval
    max_new_tokens: int = 512
    do_sample: bool = False               # greedy for eval
    seeds: List[int] = field(default_factory=lambda: [0, 1])


# ---------------------------------------------------------------------------
# Top-level run config
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    name: str
    paths: Paths = field(default_factory=Paths)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    vib: VIBConfig = field(default_factory=VIBConfig)
    grpo: GRPOTrainConfig = field(default_factory=GRPOTrainConfig)
    papo: PAPOConfig = field(default_factory=PAPOConfig)
    sr1: VisionSR1Config = field(default_factory=VisionSR1Config)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"RunConfig({self.name}): {self.model.model_id}, "
            f"GRPO={self.grpo.num_train_steps}steps, "
            f"POPE_train={self.data.pope_train_n}, "
            f"GRPO_train={self.data.grpo_train_n}"
        )


# ---------------------------------------------------------------------------
# Two preset configurations
# ---------------------------------------------------------------------------
def small_loop() -> RunConfig:
    """3B + subsets, designed to fit ~15 A100-hours total."""
    return RunConfig(name="small_loop")


def full_run() -> RunConfig:
    """7B + full datasets, designed for the conference submission."""
    cfg = RunConfig(name="full_run")
    # ---- Model ----
    cfg.model.model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    cfg.model.expected_num_layers = 28        # Qwen2.5-VL-7B has 28 decoder layers
    cfg.model.expected_num_heads = 28
    cfg.model.expected_head_dim = 128
    # ---- Data ----
    cfg.data.pope_train_n = 5400              # all of POPE-popular train
    cfg.data.pope_val_n = 1600
    cfg.data.pope_eval_n = 9000               # full POPE (all 3 splits)
    cfg.data.grpo_train_n = 47000             # Vision-SR1's full dataset size
    cfg.data.chair_eval_n = 500
    cfg.data.mmstar_eval_n = 1500             # full
    cfg.data.visualprocessbench_eval_n = 1000
    # ---- GRPO ----
    cfg.grpo.num_train_steps = 200            # Vision-SR1's setting
    cfg.grpo.per_device_train_batch_size = 2
    cfg.grpo.use_vllm = True                  # mandatory at 7B for tractable rollouts
    return cfg


# Default export for the notebook.
SMALL_LOOP = small_loop()
FULL_RUN = full_run()


if __name__ == "__main__":
    # Quick self-test: can we instantiate both configs and serialize them?
    import json
    for cfg in (SMALL_LOOP, FULL_RUN):
        print(cfg.summary())
        json.dumps(cfg.to_dict(), indent=2)  # raises if non-serializable
    print("config.py self-test: OK")
