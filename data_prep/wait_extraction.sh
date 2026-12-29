#!/usr/bin/env bash
# 추출 완료(또는 실패)를 감지하면 즉시 종료한다. 로그 마커/캐시 파일을 보고 판단하며
# tmux has-session 은 쓰지 않는다.
set -uo pipefail
L=/home/shiwon/PAL_audio/data_prep/run_audio_sep.log
FEAT=/home/shiwon/STRUCTURE/results/features
AUD_TRAIN="$FEAT/BEATs_iter3-WavCapsDataset-train-none_layer-12-c10.npy"
TXT_TRAIN="$FEAT/Qwen_Qwen2.5_0.5B-WavCapsDataset-train-none_layer-23.npy"
MAX=$((4*3600)); w=0; announced_audio=0
while [ "$w" -lt "$MAX" ]; do
    if grep -q "AUDIO_SEP_DONE" "$L" 2>/dev/null; then
        echo "RUN_EXITED: $(grep -m1 AUDIO_SEP_DONE "$L")"; exit 0; fi
    if grep -qiE "Traceback|CUDA out of memory|AssertionError" "$L" 2>/dev/null; then
        echo "ERROR_DETECTED"; grep -iE "Traceback|Error|assert" "$L" | tail -5; exit 0; fi
    if [ "$announced_audio" -eq 0 ] && [ -s "$AUD_TRAIN" ]; then
        echo "AUDIO_TRAIN_CACHE_WRITTEN $(date '+%F %T')"; announced_audio=1; fi
    if [ -s "$TXT_TRAIN" ]; then
        echo "EXTRACTION_COMPLETE $(date '+%F %T')"; exit 0; fi
    sleep 60; w=$((w+60))
done
echo "WAIT_TIMEOUT after ${MAX}s"
