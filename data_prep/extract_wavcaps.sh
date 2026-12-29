#!/usr/bin/env bash
# WavCaps AudioSet_SL 분할 zip 결합 + 해제 (Stage1_audio_data_setup.md §3.2 (A) 경로).
#
# .z01..z06 + .zip 은 py7zr 로 안 되고 재결합이 필요하다. 이 서버엔 7z 가 없고
# zip/unzip 만 있으므로 `zip -s 0 --out` 으로 단일 zip 을 만든 뒤 unzip 한다.
#
# 디스크: 원본 33.65GB + 결합본 33.65GB + 해제본 약 34GB = 피크 약 101GB.
# 결합본(중간 산출물)만 끝나고 지운다. 원본 .z0*/.zip 은 남긴다 (사용자 판단).
set -uo pipefail
ROOT=/home/shiwon/STRUCTURE/data/wavcaps
ZD="$ROOT/Zip_files/AudioSet_SL"
OUT="$ROOT/AudioSet_SL"
MERGED="$ZD/AudioSet_SL_single.zip"

n=$(ls "$ZD"/AudioSet_SL.z0* 2>/dev/null | wc -l)
[ "$n" -eq 6 ] || { echo "분할 파트가 6개가 아니다 ($n) — 다운로드 미완료"; exit 1; }
[ -s "$ZD/AudioSet_SL.zip" ] || { echo "AudioSet_SL.zip 없음"; exit 1; }
mkdir -p "$OUT"

echo "[1/3] 분할 zip 결합 -> $MERGED"
if [ ! -s "$MERGED" ]; then
    ( cd "$ZD" && zip -s 0 AudioSet_SL.zip --out "$(basename "$MERGED")" ) || exit 1
fi
ls -la "$MERGED"

echo "[2/3] 해제 -> $OUT"
unzip -n -q "$MERGED" -d "$OUT" || true     # -n: 기존 파일 건너뜀(재실행 가능)

echo "[3/3] 결합본 삭제 (원본 파트는 유지)"
rm -f "$MERGED"

GOT=$(find "$OUT" -type f \( -name '*.flac' -o -name '*.wav' -o -name '*.mp3' \) | wc -l)
echo "추출 파일 수: $GOT  (as_final.json 기준 108,317)"
echo "확장자 분포:"; find "$OUT" -type f | sed 's/.*\.//' | sort | uniq -c | sort -rn | head
echo "WAVCAPS_EXTRACT_DONE got=$GOT"
