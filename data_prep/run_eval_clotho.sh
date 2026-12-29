#!/usr/bin/env bash
# Stage 1 aud_sep — Clotho audio<->text retrieval 평가.
set -uo pipefail
cd /home/shiwon/PAL_audio
export CUDA_VISIBLE_DEVICES=1
export WANDB_MODE=offline
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pal_audio
python -m src.eval \
  --config_path configs/pal/vitl_qwen25/audio_sep.yaml \
  --ckpt "/home/shiwon/STRUCTURE/results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-/(12, 23)_nan_seed42/checkpoints/checkpoint-epoch113.pth" \
  --label aud_sep_s42_rt2 \
  --rt wavcaps_val,clotho_eval
echo "EVAL_CLOTHO_DONE rc=$?"
