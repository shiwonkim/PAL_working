#!/usr/bin/env bash
# WavCaps AudioSet_SL 다운로드 (Stage1_audio_data_setup.md §3.1 그대로).
# FreeSound/BBC/SoundBible(100GB+)은 받지 않는다 — allow_patterns로 AudioSet 파트만.
#   Zip_files/AudioSet_SL/  .z01~.z06 (각 ~5GB) + .zip (3.65GB) = 33.65 GB, 7파일
#   json_files/AudioSet_SL/as_final.json + json_files/blacklist/*
# 끝에 DONE 마커를 찍는다 (tmux has-session 으로 기다리지 말 것).
set -uo pipefail
export HF_HUB_DISABLE_XET=1          # Xet CDN 타임아웃 회피 (이 서버 알려진 이슈)
DST=/home/shiwon/STRUCTURE/data/wavcaps
mkdir -p "$DST"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pal_audio
python - "$DST" <<'PY'
import sys, os
from huggingface_hub import snapshot_download
dst = sys.argv[1]
p = snapshot_download(
    "cvssp/WavCaps", repo_type="dataset", local_dir=dst,
    allow_patterns=["Zip_files/AudioSet_SL/*",
                    "json_files/AudioSet_SL/*",
                    "json_files/blacklist/*"],
    max_workers=4,
)
print("snapshot at:", p)
tot = 0
for r, _, fs in os.walk(os.path.join(dst, "Zip_files")):
    for f in fs:
        tot += os.path.getsize(os.path.join(r, f))
print(f"Zip_files total: {tot/1024**3:.2f} GB")
PY
rc=$?
echo "WAVCAPS_DL_DONE rc=$rc"
ls -la "$DST/Zip_files/AudioSet_SL" 2>/dev/null
