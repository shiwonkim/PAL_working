#!/usr/bin/env bash
# Clotho v2.1 (Zenodo record 4783391) — 직접 배포, 게이트/토큰 없음.
# Stage1_audio_data_setup.md §4 그대로. curl -C- 로 resume (단일 urllib 은 타임아웃이
# 없어 멈출 수 있다는 그쪽 경고 반영).
set -uo pipefail
BASE=https://zenodo.org/api/records/4783391/files
DST=/home/shiwon/STRUCTURE/data/clotho
mkdir -p "$DST" && cd "$DST"

FILES=(
  clotho_audio_development.7z clotho_audio_validation.7z clotho_audio_evaluation.7z
  clotho_captions_development.csv clotho_captions_validation.csv clotho_captions_evaluation.csv
  clotho_metadata_development.csv LICENSE
)
for f in "${FILES[@]}"; do
  echo "[get] $f"
  curl -L -C - --retry 20 --retry-delay 10 --fail -o "$f" "$BASE/$f/content" \
    || echo "  !! 실패: $f"
done
ls -la

echo "[extract] 7z -> {development,validation,evaluation}/"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pal_audio
python - "$DST" <<'PY'
import sys, os, py7zr
dst = sys.argv[1]
for s in ("development", "validation", "evaluation"):
    arc = os.path.join(dst, f"clotho_audio_{s}.7z")
    if not os.path.exists(arc):
        print(f"  {s}: 아카이브 없음 — 건너뜀"); continue
    if os.path.isdir(os.path.join(dst, s)) and os.listdir(os.path.join(dst, s)):
        print(f"  {s}: 이미 해제됨 — 건너뜀"); continue
    with py7zr.SevenZipFile(arc, "r") as z:
        z.extractall(dst)
    n = len(os.listdir(os.path.join(dst, s)))
    print(f"  {s}: {n:,} files")
PY
for s in development validation evaluation; do
  [ -d "$DST/$s" ] && echo "  $s: $(ls "$DST/$s" | wc -l) files (기대 dev 3,839 / val 1,045 / eval 1,045)"
done
echo "CLOTHO_DL_DONE"
