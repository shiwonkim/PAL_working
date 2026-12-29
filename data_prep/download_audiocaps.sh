#!/usr/bin/env bash
# AudioCaps 오디오 수집: (youtube_id, start_time) -> 10s / 16kHz / mono wav
#
# AudioCaps(Kim et al. NAACL 2019)는 AudioSet 구간에 캡션을 붙인 데이터셋이라
# 공식 배포물이 CSV(annotation)뿐이고 오디오는 각자 YouTube에서 복원해야 한다.
# 삭제/지역제한된 영상은 받히지 않으므로 수집률을 반드시 기록한다 (failed.txt).
#
# 설계
#   * --download-sections 로 구간만 받는다 (전체 스트림을 받지 않음)
#   * 이미 있는 wav는 건너뛴다 -> 중단 후 재실행하면 이어받기
#   * 실패는 죽이지 않고 failed.txt 에 적고 계속 간다
#   * 병렬 4 + 요청 간 sleep: YouTube 쪽 차단을 피하기 위한 보수적인 값
#   * 끝에 DONE 마커를 찍는다 (tmux has-session 로 기다리지 말 것)
#
# 사용:
#   tmux new -d -s acdl '~/PAL_audio/data_prep/download_audiocaps.sh train 2>&1 | tee ~/PAL_audio/data_prep/dl_train.log'
#   그 다음 로그에서 AUDIOCAPS_DL_DONE 를 기다린다.
set -uo pipefail

SPLIT="${1:?usage: download_audiocaps.sh {train|val|test} [jobs]}"
JOBS="${2:-4}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSV="$HERE/audiocaps_$SPLIT.csv"
OUT="/home/shiwon/STRUCTURE/data/audiocaps/wav/$SPLIT"
FAILED="$HERE/failed_$SPLIT.txt"
YTDLP="${YTDLP:-$HOME/bin/yt-dlp}"

[ -f "$CSV" ]      || { echo "missing $CSV"; exit 1; }
[ -x "$YTDLP" ]    || { echo "missing yt-dlp at $YTDLP (set YTDLP=...)"; exit 1; }
command -v ffmpeg >/dev/null || { echo "missing ffmpeg"; exit 1; }
mkdir -p "$OUT"
: > "$FAILED"

# clip 단위 작업 목록: youtube_id<TAB>start_time (중복 캡션은 하나로)
WORK="$(mktemp)"
awk -F, 'NR>1 && $2!="" && $3!="" {print $2"\t"$3}' "$CSV" | sort -u > "$WORK"
TOTAL=$(wc -l < "$WORK")
echo "[$SPLIT] unique clips: $TOTAL -> $OUT (jobs=$JOBS)"

fetch_one() {
    local yid="$1" start="$2"
    local dst="$OUT/${yid}_${start}.wav"
    [ -s "$dst" ] && return 0                       # 이어받기
    local end=$(( start + 10 ))
    "$YTDLP" -q --no-warnings --no-progress \
        -f bestaudio \
        --download-sections "*${start}-${end}" --force-keyframes-at-cuts \
        -x --audio-format wav \
        --postprocessor-args "-ar 16000 -ac 1" \
        --sleep-requests 1 --retries 3 --socket-timeout 20 \
        -o "$OUT/${yid}_${start}.%(ext)s" \
        "https://www.youtube.com/watch?v=${yid}" >/dev/null 2>&1
    if [ -s "$dst" ]; then return 0; fi
    echo -e "${yid}\t${start}" >> "$FAILED"
    return 0
}
export -f fetch_one; export OUT YTDLP FAILED

# shellcheck disable=SC2016
xargs -a "$WORK" -d '\n' -n 1 -P "$JOBS" bash -c '
    IFS=$(printf "\t"); set -- $0; fetch_one "$1" "$2"
'
rm -f "$WORK"

GOT=$(find "$OUT" -name '*.wav' -size +0 | wc -l)
FAIL=$(wc -l < "$FAILED")
echo "[$SPLIT] got=$GOT / $TOTAL  failed=$FAIL  ($(awk -v g="$GOT" -v t="$TOTAL" 'BEGIN{printf "%.2f", 100*g/t}')% 수집률)"
echo "AUDIOCAPS_DL_DONE $SPLIT got=$GOT total=$TOTAL failed=$FAIL"
