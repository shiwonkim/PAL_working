#!/usr/bin/env bash
# Flickr-SoundNet (Senocak et al. 2018) — §4.3 audio<->image 평가셋.
#
# 왜 이 경로인가: 원 배포(SoundNet, data.csail.mit.edu)는 MP3 359GB + 프레임 62GB = 421GB
# 인데 그건 **144k 학습 서브셋**용이다. §4.3 은 평가만 하므로 5k 주석 세트면 충분하고,
# HF 미러가 그걸 4.45GB 로 담고 있다 (UnFaZeD07/FlickrSoundNet, MIT, non-gated).
# arXiv:2602.03098 이 audio->image 에 쓴 FlickrNet 이 이 데이터다.
#
# 받는 것:
#   Annotations.zip  3.62 MB  5k XML (annotator 3명)
#   Data.zip         4.45 GB  오디오 + 프레임
#   test_list.txt     250행   표준 테스트 split (Senocak repo)
# 학습용 Flickr_train_144k.txt 는 받지 않는다 (학습 안 함).
set -uo pipefail
export HF_HUB_DISABLE_XET=1
DST=/home/shiwon/STRUCTURE/data/flickr_soundnet
mkdir -p "$DST"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pal_audio

echo "=== [1/3] HF 미러 ==="
python - "$DST" <<'PY'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download("UnFaZeD07/FlickrSoundNet", repo_type="dataset",
                      local_dir=sys.argv[1], max_workers=4)
print("snapshot:", p)
PY

echo "=== [2/3] test split 목록 (Senocak repo) ==="
for f in test_list.txt supervised_test_list.txt; do
  curl -sSfL --retry 10 --retry-delay 5 \
    -o "$DST/$f" \
    "https://raw.githubusercontent.com/ardasnck/learning_to_localize_sound_source/master/$f" \
    && echo "  $f: $(wc -l < "$DST/$f") 행" || echo "  !! $f 실패"
done

echo "=== [3/3] 압축 해제 ==="
cd "$DST"
for z in Annotations.zip Data.zip; do
  [ -s "$z" ] || { echo "  !! $z 없음"; continue; }
  d="${z%.zip}"
  if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
    echo "  $z: 이미 해제됨"; continue
  fi
  echo "  $z 해제 중 ($(du -h "$z" | cut -f1))..."
  unzip -q -n "$z" -d . || echo "  !! $z 해제 실패"
done
echo "FLICKR_SOUNDNET_DL_DONE rc=$?"
ls -la "$DST" | head -12
