#!/usr/bin/env bash
# 110K (COCO2017) eval: PAL/mlp/fa/sail 3-seed + ASIF single. cls/rt + seg + grounding(3 ds).
# Checkpoints received into results_new/ (+ migrated_2 for pal s42). Standard eval sets (local).
# seg decode: pal/asif=anchor_codebook, fa=fa, sail/mlp=linear_perpatch.
# grounding: same decode, text-strategy raw. Usage: SHARD=0 NSHARD=2 GPU=0 bash run_110k_eval.sh
set -u; cd /workspace/PAL
GPU=${GPU:-0}; SHARD=${SHARD:-0}; NSHARD=${NSHARD:-2}
OUT=logs/eval_110k; mkdir -p "$OUT" scratch_eval
declare -A CFG=(
  [pal]=results_new/configs_eval/pal_110k_eval.yaml
  [mlp]=results_new/configs_eval/mlp_110k_eval.yaml
  [fa]=results_new/configs_eval/fa_110k_eval.yaml
  [sail]=results_new/configs_eval/sail_110k_eval.yaml
  [asif]=results_new/configs_eval/asif_110k_eval.yaml )
declare -A DEC=( [pal]=anchor_codebook [asif]=anchor_codebook [fa]=fa [sail]=linear_perpatch [mlp]=linear_perpatch )
declare -A SEG=( [voc2012]=data/pascal_voc [pascal_context]=data/pascal_context [ade20k]=data/ade20k )
# jobs: method:seed:wandb
JOBS="pal:42:valiant-planet-200 pal:44:deep-pyramid-248 pal:123:fluent-star-255 \
mlp:42:golden-surf-212 mlp:44:flowing-monkey-247 mlp:123:glamorous-aardvark-252 \
fa:42:sandy-snow-217 fa:44:volcanic-wood-261 fa:123:gallant-wildflower-262 \
sail:42:sleek-pyramid-215 sail:44:hardy-night-249 sail:123:dauntless-snowball-253 \
asif:42:pious-meadow-260"
resolve(){ for b in results_new migrated_2/results results; do g=$(ls $b/alignment-*-$1/*/checkpoints/checkpoint-epoch*.pth 2>/dev/null|head -1); [ -n "$g" ] && { echo "$g"; return; }; done; }
i=-1
for job in $JOBS; do
  m=${job%%:*}; rest=${job#*:}; s=${rest%%:*}; wb=${rest##*:}
  i=$((i+1)); [ $((i % NSHARD)) -ne "$SHARD" ] && continue
  ck=$(resolve "$wb"); lab="${m}_110k_s${s}"
  echo "===== [$(date '+%F %T')] $lab  ck=$(basename "$ck") ====="
  # cls/rt
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.eval --config_path "${CFG[$m]}" --ckpt "$ck" \
    --label "$lab" --zs stl10,cifar100,caltech101,dtd,eurosat --rt flickr30,coco_karpathy \
    > "$OUT/clsret_${lab}.log" 2>&1; echo "  clsret rc=$?"
  # seg
  for ds in voc2012 pascal_context ade20k; do
    CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.zero_shot_segmentation \
      --config "${CFG[$m]}" --checkpoint "$ck" --layer-img 23 --layer-txt 24 \
      --dataset $ds --data-root "${SEG[$ds]}" --methods "${DEC[$m]}" \
      --text-strategies ensemble --gpu 0 --output-csv scratch_eval/seg_${lab}_${ds}.csv \
      > "$OUT/seg_${lab}_${ds}.log" 2>&1; echo "  seg $ds rc=$?"
  done
  # grounding (flickr + referit + refcocog)
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding \
    --config_path "${CFG[$m]}" --ckpt "$ck" --method "${DEC[$m]}" --label "$lab" \
    --text-strategy raw --out_csv scratch_eval/g110k_flickr_${lab}.csv > "$OUT/gflickr_${lab}.log" 2>&1; echo "  gr flickr rc=$?"
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding_refcoco \
    --config_path "${CFG[$m]}" --ckpt "$ck" --method "${DEC[$m]}" --label "$lab" \
    --variants referit --splits val test --ann-dir data/referit --image-root data/referit/images \
    --text-strategy raw --out_csv scratch_eval/g110k_referit_${lab}.csv > "$OUT/greferit_${lab}.log" 2>&1; echo "  gr referit rc=$?"
  CUDA_VISIBLE_DEVICES=$GPU python -u -m src.evaluation.grounding_refcoco \
    --config_path "${CFG[$m]}" --ckpt "$ck" --method "${DEC[$m]}" --label "$lab" \
    --variants refcocog --splits val test --ann-dir data/refcoco --image-root data/COCO/train2014 \
    --text-strategy raw --out_csv scratch_eval/g110k_refcocog_${lab}.csv > "$OUT/grefcocog_${lab}.log" 2>&1; echo "  gr refcocog rc=$?"
  echo "===== [$(date '+%F %T')] DONE $lab ====="
done
echo "===== EVAL_110K_SHARD${SHARD}_DONE [$(date '+%F %T')] ====="
