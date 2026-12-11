#!/usr/bin/env bash
# One async GRPO training run on one GPU: rusglang serves the policy, sandboxd
# runs the tool calls, the rollout writes trajectories, and the trainer trains
# on them as they arrive and publishes new weights into rusglang.
#
#   RUSGLANG_DIR=../rusglang ./run.sh            # optimized trainer (--fast)
#   FAST=0 RUSGLANG_DIR=../rusglang ./run.sh     # baseline trainer
#
# Needs: Linux, one CUDA GPU (CUDA toolkit + Rust), bubblewrap, sudo (sandboxd
# runs as root: one uid per sandbox), python3 with torch, transformers, peft,
# safetensors, huggingface_hub. Defaults are the README benchmark's settings.
set -euo pipefail

RUSGLANG_DIR=${RUSGLANG_DIR:?set RUSGLANG_DIR to your rusglang checkout}
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
TASK=${TASK:-tabulate/1}
N_GROUPS=${N_GROUPS:-100}   # (not GROUPS: a bash built-in)
G=${G:-4}
CONCURRENT_GROUPS=${CONCURRENT_GROUPS:-2}
STEPS=${STEPS:-100}
KV_GB=${KV_GB:-16}           # rusglang's KV cap: the rest of the GPU is the trainer's
LORA_RANK=${LORA_RANK:-64}
MAX_SECS=${MAX_SECS:-400}    # per episode
FAST=${FAST:-1}

LOTUS=$(cd "$(dirname "$0")" && pwd)
RUSGLANG_DIR=$(cd "$RUSGLANG_DIR" && pwd)
OUT="$LOTUS/runs/$(date +%Y%m%d-%H%M%S)"
SERVER=127.0.0.1:7000
SANDBOXD=127.0.0.1:7070
export LOTUS_TOKEN=${LOTUS_TOKEN:-lotus-rollout}
mkdir -p "$OUT"

# GPU arch for the CUDA builds, e.g. 9.0 (H100) -> CUDA_ARCH=90
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
export CUDA_ARCH=${CAP/./} TORCH_CUDA_ARCH_LIST=$CAP

pids=()
cleanup() { for p in "${pids[@]}"; do sudo kill "$p" 2>/dev/null || kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

echo "== model"
case "$MODEL" in
  /*) MODEL_DIR=$MODEL ;;
  *) MODEL_DIR="$LOTUS/models/${MODEL##*/}"
     [ -d "$MODEL_DIR" ] || huggingface-cli download "$MODEL" --local-dir "$MODEL_DIR" ;;
esac

echo "== build rusglang-server and Lotus"
(cd "$RUSGLANG_DIR" && cargo build --release --bin rusglang-server)
(cd "$LOTUS" && cargo build --release -p sandbox -p orchestrator -p env)

echo "== tasks"
if [ ! -f "$LOTUS/data/repo_train.jsonl" ]; then
  # the repos' tests run inside the sandboxes with the system python3
  python3 -m pip install pytest pytest-cov freezegun hypothesis typeguard more_itertools wcwidth six
  (cd "$LOTUS" && PYTHON=python3 ./target/release/fetch_repos)
fi

echo "== sandboxd"
sudo -E "$LOTUS/target/release/sandboxd" --listen "$SANDBOXD" --root /tmp/lotus-sandboxes --max 1200 --warm 8 \
  2> "$OUT/sandboxd.log" &
pids+=($!)

echo "== rusglang-server"
# one GPU shared with the trainer: KV capped, and KV computed under old
# weights dropped at every update (recomputed on resume: on-policy)
RUSGLANG_KV_GB=$KV_GB RUSGLANG_STALE_KV=drop "$RUSGLANG_DIR/target/release/rusglang-server" "$MODEL_DIR" \
  --listen "$SERVER" --gpus 1 --placement local --max-seq-len 49152 > "$OUT/server.log" 2>&1 &
pids+=($!)
until grep -q "^rusglang-server ready" "$OUT/server.log"; do
  kill -0 "${pids[-1]}" 2>/dev/null || { echo "rusglang-server failed:"; tail -20 "$OUT/server.log"; exit 1; }
  sleep 2
done
grep -q "^sandboxd listening" "$OUT/sandboxd.log" || { echo "sandboxd failed:"; cat "$OUT/sandboxd.log"; exit 1; }

if [ "$FAST" = 1 ]; then
  echo "== build the trainer's kernels"
  (cd "$LOTUS/trainer" && python3 -c "import ops")
fi

echo "== run (outputs in $OUT)"
python3 "$LOTUS/trainer/train.py" --model "$MODEL_DIR" --rollouts "$OUT/rollouts.jsonl" --follow \
  --done-file "$OUT/rollouts.done" --server "$SERVER" --device cuda:0 --steps "$STEPS" --groups-per-step 1 \
  --group-size "$G" --temperature 0.6 --max-staleness 2 --lora-rank "$LORA_RANK" \
  $([ "$FAST" = 1 ] && echo --fast) > "$OUT/trainer.jsonl" &
trainer=$!
pids+=($trainer)
touch "$OUT/rollouts.jsonl"

(cd "$LOTUS" && ./target/release/rollout --server "$SERVER" --sandboxd "$SANDBOXD" --tasks data/repo_train.jsonl \
  --out "$OUT/rollouts.jsonl" --task "$TASK" --groups "$N_GROUPS" --g "$G" --concurrent-groups "$CONCURRENT_GROUPS" \
  --max-tokens 2048 --max-turns 30 --max-secs "$MAX_SECS" --max-context 49152 \
  --thinking "$([[ "$MODEL" == *Thinking* ]] && echo true || echo false)") | tee "$OUT/summary.txt"
touch "$OUT/rollouts.done"  # the trainer finishes what's left, then stops
wait "$trainer"
echo "== done: $OUT (trainer.jsonl has every step's stats and experience->weights latency)"
