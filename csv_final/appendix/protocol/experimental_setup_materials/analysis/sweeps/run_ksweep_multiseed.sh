#!/usr/bin/env bash
# K-sweep 3-seed completion: train K=32/64/128/256 for one SEED (44 or 123).
# seed42 already exists (migrated_2 wandb ckpts, evaluated); K=512 = main (3-seed).
# Configs pinned to (23,24) to match seed42. SEQUENTIAL within a seed; run two
# instances (seed44->GPU0, seed123->GPU1) for 2-way parallelism (token caches are
# mmap'd read-only -> shared page cache, RAM not doubled).
# Usage: SEED=44 GPU=0 bash run_ksweep_multiseed.sh
set -u; cd /workspace/PAL
SEED=${SEED:?set SEED=44|123}; GPU=${GPU:-0}
LOGDIR=logs/ksweep_multiseed; mkdir -p "$LOGDIR"
echo "=== [$(date '+%F %T')] K-sweep TRAIN seed$SEED on GPU$GPU: K=32,64,128,256 SEQUENTIAL ==="
for k in 32 64 128 256; do
  cfg=configs/pal/vitl_roberta/token_k${k}.yaml
  name=token_k${k}_seed${SEED}
  log=$LOGDIR/${name}.log
  echo "===== [$(date '+%F %T')] START $name ====="
  WANDB_NAME="$name" WANDB_MODE=offline WANDB_SILENT=true \
  CUDA_VISIBLE_DEVICES=$GPU \
    python -u -m src.train --config_path "$cfg" --seed "$SEED" > "$log" 2>&1
  echo "===== [$(date '+%F %T')] rc=$? DONE $name ====="
done
echo "=== [$(date '+%F %T')] KSWEEP_MULTISEED_SEED${SEED}_DONE ==="
