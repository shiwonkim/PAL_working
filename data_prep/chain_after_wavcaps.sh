#!/usr/bin/env bash
# WavCaps 다운로드 완료(DONE 마커)를 기다렸다가 Clotho 다운로드와 zip 해제를 겹쳐 돌린다.
#   - 해제는 CPU/디스크, Clotho 는 네트워크라 겹치면 전체 시간이 가장 짧다.
#   - tmux has-session 으로 기다리지 않는다 (shell-backed 세션은 안 사라짐 — 과거 7h 손실).
set -uo pipefail
D=/home/shiwon/PAL_audio/data_prep
LOG="$D/dl_wavcaps.log"
MAX=$((6*3600))      # 6시간 상한
waited=0
echo "[chain] WAVCAPS_DL_DONE 대기 중 (log=$LOG)"
until grep -q "WAVCAPS_DL_DONE" "$LOG" 2>/dev/null; do
    sleep 60; waited=$((waited+60))
    if [ "$waited" -ge "$MAX" ]; then
        echo "[chain] 6시간 초과 — 중단. 다운로드 상태를 직접 확인할 것"
        echo "CHAIN_ABORTED timeout"; exit 1
    fi
    if [ $((waited % 600)) -eq 0 ]; then
        echo "[chain] ${waited}s 경과 — $(du -sh /home/shiwon/STRUCTURE/data/wavcaps | cut -f1)"
    fi
done
echo "[chain] WavCaps 완료 감지 ($(grep -m1 WAVCAPS_DL_DONE "$LOG"))"

# 네트워크가 빈 시점에 Clotho 를 별도 세션으로 띄우고, 이 세션은 해제를 돈다.
tmux new -d -s clothodl "$D/download_clotho.sh 2>&1 | tee $D/dl_clotho.log"
echo "[chain] Clotho 다운로드 시작 (tmux clothodl, log=$D/dl_clotho.log)"

"$D/extract_wavcaps.sh"
echo "CHAIN_DONE"
