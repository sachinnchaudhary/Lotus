# Lotus

Lotus is an optimized RL infrastructure, with custom training kernels, built around an RL environment of coding tasks. Lotus uses [rusglang](https://github.com/sachinnchaudhary/rusglang) as its inference engine, plus a standard PyTorch + Hugging Face trainer with the kernels embedded in it.

Blog post: [Lotus](https://sachinnchaudhary.github.io/Lotus.html)

## Components

- **`env/`**: the environments (coding problems and repo bug fixes), their tools, episodes and rewards.
- **`sandbox/`**: isolated sandboxes for running the model's tool calls (`sandboxd`, a pool with warm templates and forks).
- **`orchestrator/`**: the rollout driver: runs GRPO groups against rusglang and the sandboxes, and writes trajectories.
- **`trainer/`**: the GRPO trainer (LoRA). It trains on trajectories as they arrive (async, with bounded staleness) and publishes new weights to rusglang over CUDA IPC after every step.

## Trainer optimizations

`trainer/train.py --fast` swaps the baseline (HF Qwen3 + PEFT) for `trainer/model.py`, which computes the same function on custom kernels:

- **Fused LoRA linear** (`kernels/lora.cu`): q|k|v and gate|up each run as one grouped projection.
- **Fused lm_head + log-softmax + gather** (`kernels/logprob.cu`): computes log-probs over the vocabulary in chunks, never builds the full logits, and only at scored positions.
- **Fused RMSNorm** (`kernels/rmsnorm.cu`).
- **Fused q/k-norm + RoPE** (`kernels/qk_rope.cu`): reads q and k straight from the q|k|v output.
- **Fused SwiGLU** (`kernels/swiglu.cu`): reads the gate|up output directly.

The `--fast` path also adds:

- **Varlen packing**: a step's trajectories run as one packed batch, with attention computed per sequence.
- **Selective checkpointing**: attention outputs are kept within a memory budget; everything else is recomputed.
- **Fused LoRA merge into the publish buffer**: `W + s·B·A` is written straight into the weights rusglang loads.
- **Zero-advantage skip**: when every reward in a group is equal, the forward/backward is skipped. AdamW still takes its step with zero gradients, so the math is unchanged.

## Benchmark

**Setup:** one H100 shared by rusglang and the trainer; Qwen3-4B-Instruct-2507; one task (`tabulate/1`); 100 GRPO groups of 4 rollouts; 1 group per step; LoRA rank 64; max staleness 2. The baseline is the same pipeline without `--fast`.

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Wall clock | 1,832 s | 1,494 s | −18% |
| Trajectories/hour (and traj/$ on the same H100) | 785 | 962 | +23% |
| Updates/hour | 196 | 240 | +23% |
| Experience→weights, p50 | 8.9 s | 4.0 s | 2.2× faster |
| Experience→weights, p90 | 23.7 s | 19.9 s | −16% |
| Experience→weights, max | 205 s | 79 s | −62% |
| Train time inside latency, p50 / p90 | 5.8 / 9.0 s | 0.02 / 6.0 s | |
| Weight sync, p50 | 0.16 s | 0.08 s | 2× faster |
| Trainer share of wall clock | 38% | 13% | GPU time moved to rollouts (60% → 86%) |
| Train time wasted on no-signal steps | 511 s | 1.4 s | ~eliminated |
| Training speed, signal steps | 1.09 ms/token | 0.95 ms/token | 1.15× |
| Train/inference mismatch | 0.0076, 1.2% clipped | 0.0083, 0.97% clipped | same |
| OOM steps / stale-dropped trajectories | 0 / 19 | 0 / 18 | same |

Most of the speedup comes from the zero-advantage skip and the faster weight sync; the kernels give about 1.15× on training compute. Both runs learned the task (the solve rate saturates near 100%).

## Run

One command runs a full training run on one GPU (Linux), with the benchmark's settings:

```bash
git clone --recursive https://github.com/sachinnchaudhary/rusglang.git
RUSGLANG_DIR=./rusglang ./run.sh            # optimized trainer
FAST=0 RUSGLANG_DIR=./rusglang ./run.sh     # baseline trainer
```

downloads the model, builds rusglang and Lotus, prepares the tasks, starts `sandboxd` and `rusglang-server`, then runs the rollout and the trainer together. Outputs go to `runs/<timestamp>/`; `trainer.jsonl` has every step's stats and experience→weights latency.

## Requirements

- **Sandboxes:** Linux, with [bubblewrap](https://github.com/containers/bubblewrap) installed and `sandboxd` running as root (each sandbox gets its own uid). The design works around [Modal](https://modal.com)'s gVisor limits (templates and forks are copies, since overlay mounts are blocked there; resource limits are rlimits, since cgroups aren't enforced there), and it also runs on any regular Linux host. The client builds on any OS.
- **Trainer:** a CUDA GPU, PyTorch with the CUDA toolkit (the kernels compile on first import), `transformers` and `peft`.
- **Inference:** [rusglang](https://github.com/sachinnchaudhary/rusglang).
