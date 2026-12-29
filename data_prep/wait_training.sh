#!/usr/bin/env bash
# 학습이 몇 epoch 진행되거나(= OOM 고비 통과) 실패하면 종료한다.
set -uo pipefail
L=/home/shiwon/PAL_audio/data_prep/run_audio_sep.log
MAX=$((3*3600)); w=0; lr_seen=0
while [ "$w" -lt "$MAX" ]; do
    if grep -qiE "OutOfMemoryError|Traceback" "$L" 2>/dev/null; then
        echo "ERROR_DETECTED"; grep -iE "OutOfMemory|Error" "$L" | tail -3; exit 0; fi
    if grep -q "AUDIO_SEP_DONE" "$L" 2>/dev/null; then
        echo "RUN_EXITED: $(grep -m1 AUDIO_SEP_DONE "$L")"; exit 0; fi
    if [ "$lr_seen" -eq 0 ] && grep -q "Using learning rate" "$L" 2>/dev/null; then
        echo "LR_FOUND: $(grep -m1 -o 'Using learning rate: .*' "$L")"; lr_seen=1; fi
    # epoch 진행바가 5 이상 -> OOM 고비(epoch 1) 통과
    n=$(tr '\r' '\n' < "$L" | grep -oE "\| [0-9]+/1000 \[" | tail -1 | grep -oE "[0-9]+" | head -1)
    if [ -n "${n:-}" ] && [ "$n" -ge 5 ] 2>/dev/null; then
        echo "TRAINING_STABLE epoch=$n $(date '+%F %T')"; exit 0; fi
    sleep 60; w=$((w+60))
done
echo "WAIT_TIMEOUT"
