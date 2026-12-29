#!/usr/bin/env bash
# Stage 1 aud_sep (3.1): WavCaps AudioSet_SL x BEATs_iter3 x Qwen2.5-0.5B, PAL K=512.
#
# 한 번의 실행이 [오디오 토큰 추출 -> 텍스트 토큰 추출 -> LR finder -> 학습] 을 모두 한다
# (추출 전용 entry point 는 없다; prepare_features 가 추출 단계 겸용).
#
# GPU: **반드시 GPU1**. GPU0 은 다른 사용자의 학습이 돌고 있어 절대 건드리지 않는다.
#   CUDA_VISIBLE_DEVICES=1 로 물리 GPU1 이 프로세스에는 "cuda:0" 으로 보인다 —
#   따라서 로그에 "GPU 0" 이라고 찍혀도 GPU0 이 아니다.
#
# 예상 비용: 오디오 캐시 92,586 x 496 x 768 fp16 = 63.9 GB (+ val 1.77 GB),
#   flac 디코딩 단일스레드(num_workers=0) 약 26분 + BEATs forward.
#
# tmux has-session 으로 기다리지 말 것 — 로그의 AUDIO_SEP_DONE 마커를 볼 것.
set -uo pipefail
cd /home/shiwon/PAL_audio
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_DISABLE_XET=1
# 이 env 에서 wandb 온라인 init 이 CommError 로 실패한다 (자격증명/네트워크).
# 이 서버는 오프라인 런 전례가 많다 (STRUCTURE/wandb 에 offline-run 168개).
# 오프라인은 디스크에 전부 기록하고 나중에 `wandb sync` 로 업로드 가능하다.
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # token-level batch 4096 단편화 방지
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pal_audio

echo "=== 시작 $(date '+%F %T') ==="
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
echo "--- config: configs/pal/vitl_qwen25/audio_sep.yaml ---"

python -m src.train --config_path configs/pal/vitl_qwen25/audio_sep.yaml \
    --wandb_notes "Stage1 aud_sep: WavCaps92586 x BEATs_iter3(L12) x Qwen2.5-0.5B(L23), K=512 tau_p=0.03"
rc=$?

echo "=== 종료 $(date '+%F %T') rc=$rc ==="
du -sh results/features 2>/dev/null
ls -la results/features/ 2>/dev/null | grep -E "BEATs|Qwen" | awk '{printf "  %8.2f GB  %s\n", $5/1073741824, $9}'
echo "AUDIO_SEP_DONE rc=$rc"
