#!/usr/bin/env bash
# Clotho v2.1 (Zenodo 4783391) — 완료될 때까지 이어받는다.
#
# 기존 download_clotho.sh 는 파일당 curl 1회(--retry 20)라, Zenodo 가 느려 재시도를
# 소진하면 그대로 포기했다 (실제로 3개 전부 그렇게 실패). 여기서는 원격
# Content-Length 와 로컬 크기를 비교해 **완료될 때까지 바깥 루프로 재개**한다.
# curl -C - 가 이어받기를 하므로 중간에 죽여도 손실이 없다.
set -uo pipefail
BASE=https://zenodo.org/api/records/4783391/files
DST=/home/shiwon/STRUCTURE/data/clotho
mkdir -p "$DST" && cd "$DST"
MAX_TRIES=60          # 파일당 바깥 재시도 상한
AUDIO=(clotho_audio_development.7z clotho_audio_validation.7z clotho_audio_evaluation.7z)
META=(clotho_captions_development.csv clotho_captions_validation.csv clotho_captions_evaluation.csv
      clotho_metadata_development.csv LICENSE)

remote_size() {  # 리다이렉트 따라가서 Content-Length
    curl -sIL --max-time 60 "$BASE/$1/content" 2>/dev/null \
        | awk 'BEGIN{IGNORECASE=1} /^content-length:/{n=$2} END{gsub(/\r/,"",n); print n+0}'
}
local_size() { [ -f "$1" ] && stat -c %s "$1" || echo 0; }

fetch() {
    local f="$1" want try=0 have
    want=$(remote_size "$f")
    [ "${want:-0}" -eq 0 ] && { echo "  [$f] 원격 크기 조회 실패 — 크기 검증 없이 1회 시도"; want=-1; }
    while :; do
        have=$(local_size "$f")
        if [ "$want" -gt 0 ] && [ "$have" -ge "$want" ]; then
            echo "  [$f] 완료 $((have/1048576)) MB"; return 0; fi
        try=$((try+1))
        [ "$try" -gt "$MAX_TRIES" ] && { echo "  [$f] 상한 $MAX_TRIES 회 초과 — 중단 ($((have/1048576))/$((want/1048576)) MB)"; return 1; }
        echo "  [$f] 시도 $try  ($((have/1048576))/$(( want>0 ? want/1048576 : 0 )) MB)"
        curl -L -C - --retry 20 --retry-delay 10 \
             --speed-time 120 --speed-limit 1024 \
             -o "$f" "$BASE/$f/content" 2>/dev/null
        [ "$want" -lt 0 ] && return 0          # 크기 모르면 1회로 종료
        sleep 15
    done
}

echo "=== 메타데이터 ==="
for f in "${META[@]}"; do [ -s "$f" ] && echo "  [$f] 이미 있음" || fetch "$f"; done
echo "=== 오디오 ==="
rc=0; for f in "${AUDIO[@]}"; do fetch "$f" || rc=1; done

echo "=== 해제 ==="
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pal_audio
python - "$DST" <<'PY'
import sys, os, py7zr
dst = sys.argv[1]
for s in ("development", "validation", "evaluation"):
    arc = os.path.join(dst, f"clotho_audio_{s}.7z"); d = os.path.join(dst, s)
    if not os.path.exists(arc): print(f"  {s}: 아카이브 없음"); continue
    if os.path.isdir(d) and os.listdir(d): print(f"  {s}: 이미 해제됨 ({len(os.listdir(d)):,})"); continue
    try:
        with py7zr.SevenZipFile(arc, "r") as z: z.extractall(dst)
        print(f"  {s}: {len(os.listdir(d)):,} files")
    except Exception as e:
        print(f"  {s}: 해제 실패 — {type(e).__name__}: {e}  (다운로드 미완료일 수 있음)")
PY
for s in development validation evaluation; do
  [ -d "$DST/$s" ] && echo "  $s: $(ls "$DST/$s" | wc -l) files  (기대 dev 3,839 / val 1,045 / eval 1,045)"
done
echo "CLOTHO_DL_DONE rc=$rc"
