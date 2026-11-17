#!/usr/bin/env bash
# Visual Genome phrase grounding (pointing-game) via the EXISTING generic JSONL
# evaluator (src/evaluation/grounding_refcoco.py). Requires data/visual_genome/
# vg_test.jsonl (build_vg_grounding.py) + images under data/visual_genome/images/.
#   decode map: pal->anchor_codebook  (fa->fa, {linear,mlp,sail}->linear_perpatch)
set -u
CKPT="${CKPT:?set CKPT to a trained checkpoint .pth}"
CONFIG="${CONFIG:-configs/pal/vitl_roberta/token_k512.yaml}"
METHOD="${METHOD:-anchor_codebook}"
LABEL="${LABEL:-pal_vg}"
GPU="${GPU:-0}"
cd /workspace/PAL
CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding_refcoco \
  --config_path "$CONFIG" --ckpt "$CKPT" --method "$METHOD" --label "$LABEL" \
  --variants vg --splits test \
  --ann-dir data/visual_genome --image-root data/visual_genome/images \
  --text-strategy raw \
  --out_csv "scratch_eval/grounding_vg_${LABEL}.csv"
