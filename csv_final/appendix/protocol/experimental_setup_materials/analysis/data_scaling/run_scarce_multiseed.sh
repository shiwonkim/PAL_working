#!/usr/bin/env bash
# Stage 1 (TRAIN ONLY) of the 3-seed data-scale sweep. Seeds 44 + 123 (42 already
# done) x sizes 500..50000 x 5 methods = 70 runs. Checkpoints only; eval is a
# separate later batch (src/eval.py + seg CLI). FULLY SEQUENTIAL — token runs
# (pal/fa/sail) mmap the ~200G RoBERTa+ViT-L token caches, so no overlap.
#
# Seed-suffixed WANDB_NAME so these do NOT overwrite the seed42 results dirs:
#   PAL      -> n<size>_seed<S>                       (seed42 was: n<size>)
#   baseline -> <tag>_n<size>_seed<S>                 (seed42 was: <tag>_n<size>)
set -u
cd /workspace/PAL
GPU="${GPU:-1}"
LOGDIR=/workspace/PAL/logs/scarce_multiseed
mkdir -p "$LOGDIR"

SIZES=(500 1000 2000 5000 10000 20000 50000)
SEEDS=(44 123)
# tag | config  (PAL first; pooled linear/mlp are fastest; token fa/sail last)
RUNS=(
  "n|configs/pal/vitl_roberta/token_k512.yaml"
  "linear_d512_struct_n|configs/linear/vitl_roberta/linear_d512_struct.yaml"
  "mlp_d512_struct_n|configs/mlp/vitl_roberta/mlp_d512_struct.yaml"
  "fa_d512_n|configs/fa/vitl_roberta/fa_d512.yaml"
  "sail_star_concat_n|configs/sail/vitl_roberta/sail_star_concat.yaml"
)

echo "=== [$(date '+%F %T')] scarce multiseed TRAIN: seeds ${SEEDS[*]} x sizes ${SIZES[*]} x 5 methods, GPU $GPU, SEQUENTIAL ==="
for seed in "${SEEDS[@]}"; do
  for size in "${SIZES[@]}"; do
    for entry in "${RUNS[@]}"; do
      tag="${entry%%|*}"; cfg="${entry##*|}"
      name="${tag}${size}_seed${seed}"
      log="$LOGDIR/${name}.log"
      echo "===== [$(date '+%F %T')] START $name ====="
      WANDB_NAME="$name" WANDB_MODE=offline WANDB_SILENT=true \
      CUDA_VISIBLE_DEVICES="$GPU" \
        python -u -m src.training.train_subset \
          --config_path "$cfg" --samples "$size" --seed "$seed" > "$log" 2>&1
      echo "===== [$(date '+%F %T')] rc=$? DONE $name ====="
    done
  done
done
echo "=== [$(date '+%F %T')] ALL_SCARCE_MULTISEED_TRAIN_DONE ==="
