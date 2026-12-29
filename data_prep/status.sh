#!/usr/bin/env bash
# Stage 1 aud_sep 현황 한 눈에. 자고 일어나서 이것만 돌리면 된다.
#   ~/PAL_audio/data_prep/status.sh
D=/home/shiwon/PAL_audio/data_prep
CL=/home/shiwon/STRUCTURE/data/clotho

echo "══ 학습 (seed 42) ══"
if grep -q "AUDIO_SEP_DONE" "$D/run_audio_sep.log" 2>/dev/null; then
    echo "  종료: $(grep -m1 AUDIO_SEP_DONE "$D/run_audio_sep.log")"
    grep -iE "Early stopping|best epoch|Saved|saved to" "$D/run_audio_sep.log" | tail -3
else
    echo "  진행: $(tr '\r' '\n' < "$D/run_audio_sep.log" | grep -oE '[0-9]+/1000 \[[^]]*\]' | tail -1)"
fi
n=$(grep -cE "Traceback|OutOfMemoryError" "$D/run_audio_sep.log" 2>/dev/null | head -1); n=${n:-0}
[ "$n" -gt 0 ] && { echo "  ⚠ 에러 $n 건:"; grep -iE "OutOfMemoryError|Error" "$D/run_audio_sep.log" | tail -3; } \
               || echo "  에러 없음"
grep -oE "Using learning rate: [0-9.]+" "$D/run_audio_sep.log" | tail -1 | sed 's/^/  /'

echo
echo "══ Clotho ══"
for f in development validation evaluation; do
    a="$CL/clotho_audio_$f.7z"
    [ -f "$a" ] && printf "  %-12s %7.1f MB" "$f" "$(( $(stat -c %s "$a") / 1048576 ))" || printf "  %-12s 없음" "$f"
    [ -d "$CL/$f" ] && echo "   해제됨 $(ls "$CL/$f" | wc -l) files" || echo "   (해제 전)"
done
grep -E "CLOTHO_DL_DONE|상한" "$D"/dl_clotho4.log 2>/dev/null | tail -2 | sed 's/^/  /'

echo
echo "══ 자원 ══"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/  GPU/'
df -h /home | tail -1 | awk '{print "  disk "$4" free ("$5" used)"}'
tmux ls 2>/dev/null | sed 's/^/  tmux /'

echo
echo "══ 체크포인트 ══"
find /home/shiwon/STRUCTURE/results -maxdepth 2 -name "*.pt" -newermt "2026-12-22 03:00" 2>/dev/null \
    | head -5 | sed 's/^/  /' || true
[ -z "$(find /home/shiwon/STRUCTURE/results -maxdepth 2 -name '*.pt' -newermt '2026-12-22 03:00' 2>/dev/null)" ] \
    && echo "  아직 없음 (학습 종료 시 저장)"
