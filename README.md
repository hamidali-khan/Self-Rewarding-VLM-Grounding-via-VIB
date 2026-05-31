# VIB-Self-Reward GRPO — Implementation Bundle

**AI623 Group 16** — Conference project: *Self-Rewarding VLM Grounding via Attention Information Bottleneck*

This bundle implements the small-loop validation pipeline described in the
proposal, ready to run on Colab Pro A100 (40 GB).

---

## Files

| File | Lines | Purpose |
|------|------:|---------|
| `config.py`            | 280 | Single source of truth — `SMALL_LOOP` (3B + subsets) and `FULL_RUN` (7B + full) presets |
| `data_utils.py`        | 380 | POPE/CHAIR/MathVista/MMStar loaders + image-disjoint splitter |
| `model_utils.py`       | 420 | VLM loading (Qwen2.5-VL + QLoRA) + attention extraction hook system |
| `vib_module.py`        | 410 | Variational Information Bottleneck probe + training loop |
| `reward_fns.py`        | 430 | TRL reward callables: accuracy / format / VIB / Vision-SR1 |
| `grpo_runner.py`       | 350 | Unified launcher for vanilla GRPO / PAPO / Vision-SR1 / OURS / SFT |
| `eval_utils.py`        | 470 | Bootstrap CIs + per-benchmark evaluators |
| `failure_analysis.py`  | 360 | Qualitative bucket analysis + Section-4 figure rendering |
| `main.ipynb`           | — | 17-cell orchestrator notebook (re-entrant from Drive) |
| `build_notebook.py`    | 540 | Notebook generator (run only when modifying cells) |
| `tests/integration_test.py` | 100 | Cross-module data-flow validation |

---

## Sub-agent validation (this session)

Every module below was written, then audited by adversarial reviewer personas
(correctness · edge-case · ML-best-practices · integration · compute-reality)
and stress-tested with executable self-tests. Bugs caught before delivery:

| Bug | Where | Caught by |
|---|---|---|
| Numeric match ran on normalized strings (decimals stripped) | `reward_fns.make_accuracy_reward` | Edge-case reviewer |
| Vision-SR1 second-pass used `question = ""` | `reward_fns.make_visionsr1_visual_reward` | Integration reviewer |
| pyarrow refused mixed `str` and `list` content fields | `grpo_runner.to_trl_vlm_dataset` | Stress test (real failure) |
| Qwen2.5-VL canonical decoder path missing from locator | `model_utils._get_decoder_layers` | Path-probe reviewer |
| VIB load couldn't auto-recover encoder dims with residual blocks | `vib_module.load_vib` | Integration test |

**All 23 individual self-tests + the cross-module integration test now pass.**

```text
config.py                           OK (3 checks)
data_utils.py                       OK (2 checks)
model_utils.py                      OK (5 checks)
vib_module.py                       OK (4 checks, AUPRC=0.878 on separable problem)
reward_fns.py                       OK (6 checks)
grpo_runner.py                      OK (2 checks)
eval_utils.py                       OK (5 checks)
failure_analysis.py                 OK (4 checks)
tests/integration_test.py           OK (4 checks, end-to-end data flow)
```

---

## Colab Quickstart

1. Upload the entire `vib_grpo_project/` folder to your Drive at
   `MyDrive/vib_grpo_project/`.
2. Open `main.ipynb` in Colab Pro **with A100 GPU runtime** (40 GB).
3. **Run cells in order**. Each cell checks its outputs in Drive and resumes
   from the last completed step — Colab session deaths are not catastrophic.
4. **First run will take ~12–15 hours** of A100 wall time:
   - Stage-1 bulk feature extraction: ~1.5 h (3000 forward passes)
   - VIB training: ~5 min (cached features, CPU-fast)
   - 4 RL trainings × 60 steps × 4 generations: ~9 h total
   - Eval suite (5 methods × 4 benchmarks): ~3 h
5. After Cell 16, all five **Decision Gates** print PASS/FAIL. Proceed to 7B
   only if all gates pass.

For local / sandbox runs without Drive, set:
```python
import os
os.environ["PROJECT_ROOT"] = "/path/to/local/dir"
```
and skip Cell 1's Drive mount block.

---

## Decision gates (Cell 16)

| # | Criterion | Action if FAIL |
|---|-----------|----------------|
| 1 | VIB val AUPRC ≥ 0.85 on POPE-popular | More epochs, mid-deep layer subset, different feature_position |
| 2 | All 4 RL trainings complete ≥ 50 steps stably | Inspect TRL logs; reduce batch / disable vLLM |
| 3 | Vanilla GRPO beats vanilla 3B on ≥1 benchmark | Setup is broken — debug TRL config |
| 4 | OURS POPE F1 ≥ B2 AND MathVista ≥ B2 − 1pp | Fall back to scoped Option A (PRM vs EVPV) |
| 5 | Failure analysis interpretable (figure renders) | Inspect `qualitative/` outputs |

---

## Switching to FULL_RUN

In Cell 2, change:
```python
from config import FULL_RUN
CFG = FULL_RUN
```

This swaps to Qwen2.5-VL-7B-Instruct with full POPE / 47k GRPO mix /
200 GRPO steps / vLLM colocate. Expect ~70 A100-hours.
