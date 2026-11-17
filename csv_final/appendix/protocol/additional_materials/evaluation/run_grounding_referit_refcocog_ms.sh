#!/usr/bin/env bash
# ReferItGame (held-out) + RefCOCOg (in-domain) pointing-game, seed44/123, 5 main methods.
# Extends seed42 (scratch_eval/grounding_{referit,refcoco}_<m>.csv) to 3-seed for the appendix.
# Same protocol as seed42 runners: grounding_refcoco.py generic JSONL loader, text-strategy=raw.
#   decode map (seg == grounding): pal->anchor_codebook, fa->fa, {linear,mlp,sail}->linear_perpatch
# Usage: SEED=44 GPU=0 bash run_grounding_referit_refcocog_ms.sh   (launch one per GPU)
set -u
SEED=${SEED:?set SEED}
GPU=${GPU:-0}
OUT=logs/grounding_ms
mkdir -p "$OUT" scratch_eval

declare -A CFG=(
  [pal]=configs/pal/vitl_roberta/token_k512.yaml
  [fa]=configs/fa/vitl_roberta/fa_d512.yaml
  [linear]=configs/linear/vitl_roberta/linear_d512_struct.yaml
  [mlp]=configs/mlp/vitl_roberta/mlp_d512_struct.yaml
  [sail]=configs/sail/vitl_roberta/sail_star_concat.yaml
)
declare -A DEC=( [pal]=anchor_codebook [fa]=fa [linear]=linear_perpatch [mlp]=linear_perpatch [sail]=linear_perpatch )
declare -A STEM=( [pal]=token_k512 [fa]=fa_d512 [linear]=linear_d512_struct [mlp]=mlp_d512_struct [sail]=sail_star_concat )

resolve_ckpt() { ls results/alignment-*-${1}_seed${2}/*seed${2}/checkpoints/checkpoint-epoch*.pth 2>/dev/null | head -1; }

echo "=== [$(date '+%F %T')] grounding referit+refcocog seed$SEED GPU$GPU ==="
for m in pal fa linear mlp sail; do
  ck=$(resolve_ckpt "${STEM[$m]}" "$SEED")
  if [ -z "$ck" ]; then echo "!!! MISSING ckpt $m seed$SEED — skip"; continue; fi

  echo "===== [$(date '+%F %T')] REFERIT $m seed$SEED ====="
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding_refcoco \
    --config_path "${CFG[$m]}" --ckpt "$ck" --method "${DEC[$m]}" --label "${m}_seed${SEED}" \
    --variants referit --splits val test \
    --ann-dir data/referit --image-root data/referit/images \
    --text-strategy raw \
    --out_csv "scratch_eval/grounding_referit_${m}_seed${SEED}.csv" \
    > "$OUT/referit_${m}_seed${SEED}.log" 2>&1
  echo "===== [$(date '+%F %T')] rc=$? referit $m seed$SEED ====="

  echo "===== [$(date '+%F %T')] REFCOCOG $m seed$SEED ====="
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding_refcoco \
    --config_path "${CFG[$m]}" --ckpt "$ck" --method "${DEC[$m]}" --label "${m}_seed${SEED}" \
    --variants refcocog --splits val test \
    --ann-dir data/refcoco --image-root data/COCO/train2014 \
    --text-strategy raw \
    --out_csv "scratch_eval/grounding_refcocog_${m}_seed${SEED}.csv" \
    > "$OUT/refcocog_${m}_seed${SEED}.log" 2>&1
  echo "===== [$(date '+%F %T')] rc=$? refcocog $m seed$SEED ====="
done
echo "=== [$(date '+%F %T')] DONE seed$SEED ==="
