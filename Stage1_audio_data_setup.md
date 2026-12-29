# Stage 1 오디오 데이터 셋업 (재현용)

작성 2026-12-21. 다른 서버에서 **동일 세팅**으로 오디오 데이터를 받기 위한 정확한 절차.
학습 = **WavCaps AudioSet_SL**, 평가/dev = **Clotho v2.1**, 인코더 = **BEATs_iter3 (SSL)**.
결정 근거·코드는 `Stage1_spec.md`, `.claude-memory/stage1-audio-infra.md` 참고.

두 서버가 같은 클립을 쓰도록, 아래 **소스·블랙리스트·추출 방법을 그대로** 따른다.

---

## 0. 디렉토리 레이아웃 (목표)
```
data/wavcaps/Zip_files/AudioSet_SL/AudioSet_SL.z01 … .z06, .zip   # 분할 zip (~36GB)
data/wavcaps/json_files/AudioSet_SL/as_final.json                 # 캡션
data/wavcaps/json_files/blacklist/*.json                          # 누수 제거용
data/wavcaps/AudioSet_SL/<extracted wavs>                         # 추출 결과
data/clotho/clotho_audio_{development,validation,evaluation}.7z
data/clotho/clotho_captions_{development,validation,evaluation}.csv
data/clotho/{development,validation,evaluation}/<wavs>            # 추출 결과
models_ckpt/beats/BEATs_iter3.pt
```

## 1. 의존성
```
pip install soundfile py7zr huggingface_hub          # torchaudio 2.1.2, ffmpeg 전제
# 분할 zip 추출용(둘 중 하나): conda install -c conda-forge p7zip  (7z)  또는  zip unzip
```
HF 다운로드는 **토큰 필요**(비인증은 429 레이트리밋). `huggingface-cli login` 또는
`HF_TOKEN` 환경변수. read 권한이면 충분.

> ⚠️ 교훈: AudioCaps 개별-wav 미러(`inogii/audiocaps`, 5만 파일)는 **인증해도 429**로 실패,
> `confit/audiocaps`는 **gated**. 그래서 **파일 수가 적은** 소스(cvssp/WavCaps 분할 zip,
> Clotho Zenodo)를 쓴다. 다른 미러로 바꾸지 말 것 — 클립 구성이 달라진다.

---

## 2. BEATs 체크포인트 (SSL, finetune 금지)
```python
from huggingface_hub import hf_hub_download
hf_hub_download("lpepino/beats_ckpts", "BEATs_iter3.pt", local_dir="models_ckpt/beats")
```
- **`BEATs_iter3.pt`만** (SSL). `*_plus_AS2M*`/`*_finetuned_*`는 **쓰지 않는다**(라벨 누수).
- 확인값: 361.5MB, `encoder_embed_dim=768`, 12 layers, 10초@16kHz → **496 tokens**.
- 로더(`src/models/backbones/audio_models.py`)가 finetune판이면 `raise`로 거른다.

---

## 3. WavCaps AudioSet_SL (학습)

### 3.1 다운로드 (AudioSet 파트만, 다른 소스 제외)
HF `cvssp/WavCaps` (dataset, **NOT gated**). FreeSound/BBC 등 100GB+는 받지 않는다.
```python
from huggingface_hub import snapshot_download
snapshot_download(
    "cvssp/WavCaps", repo_type="dataset", local_dir="data/wavcaps",
    allow_patterns=["Zip_files/AudioSet_SL/*",
                    "json_files/AudioSet_SL/*",
                    "json_files/blacklist/*"],
    max_workers=4,
)
```
- 오디오: `AudioSet_SL.z01`~`.z06` (각 5,369MB) + `AudioSet_SL.zip` (3,916MB) = **분할 zip ~36GB, 7파일**.
- 캡션: `json_files/AudioSet_SL/as_final.json` (15MB). 스키마 `{"data":[{"id":"Y<ytid>.wav","caption":..,"audio":"wav_path","duration":<float>}, …]}`, **108,317 클립, 캡션 1개/클립**.
  - ⚠️ **길이는 "전부 10초"가 아님** (초기 오기 수정): 전수 집계 `==10.0s` 83,406 / `<9.9s` **11,409 (10.5%)** / `==0.0s` **6개(손상)** / max 10.011. `duration`은 **float**(스펙 초안의 `"10.0"` 문자열 표기는 틀림). → 짧은 클립은 `_WaveformTransform`이 뒤를 0으로 패딩하므로 **패딩 마스크 필수**(아래 §3.4), 0.0초는 드롭.
  - ⚠️ **캡션 중복 12.1%**: 92,586행 중 유일 캡션 81,362개(`"Music is playing."` 2,045회 등, ChatGPT weak label 결과). 기본 방침 = **그대로 두고** supplementary 명시 + caption-dedup ablation. `drop_duplicates`는 `image_path` 기준이라 1클립=1캡션에선 no-op.

### 3.2 분할 zip 추출
분할 zip(.z01…)은 py7zr로 안 되고 재결합이 필요하다. 둘 중 하나:
```bash
cd data/wavcaps/Zip_files/AudioSet_SL
# (A) zip/unzip
zip -s 0 AudioSet_SL.zip --out AudioSet_SL_single.zip
unzip AudioSet_SL_single.zip -d ../../AudioSet_SL
# (B) p7zip (모든 파트가 같은 폴더에 있으면 .zip만 지정)
7z x AudioSet_SL.zip -o../../AudioSet_SL
```
> 추출 후 **실제 파일명/확장자 확인 필수**: json id는 `Y<ytid>.wav`이지만 파일은 `.flac`일 수 있다.
> 로더(`WavCapsDataset._resolve`)가 `.flac/.wav/.mp3` 순으로 찾는다. 샘플레이트도 확인(→16k 리샘플은
> feature 추출 시 `_WaveformTransform`이 자동 수행).

### 3.3 블랙리스트 (평가셋 누수 제거 — 필수)
WavCaps 저자 제공 `json_files/blacklist/*`. **반드시** 아래 둘을 적용:
| 파일 | 용도 | AudioSet 제외 수 |
|---|---|---|
| `blacklist_exclude_test_ac.json` | AudioCaps **test** 제거 (§4.1) | 1,451 |
| `blacklist_exclude_ub8k_esc50_vggsound.json` | **VGGSound**/ESC50/UB8K 제거 (§4.3) | 15,510 |

- 포맷: `{"AudioSet":[ "Y<ytid>.wav", … ], "FreeSound":[…]}` — json id와 동일 포맷.
- 매칭: 확장자만 제거(Y 유지) 후 집합 비교. 두 리스트 합집합(중복 제외) 적용 시
  **15,731개 제거 → 92,586 학습 클립**. (AudioCaps val까지 빼려면 `exclude_all_ac`를 쓰되
  기본은 test+vggsound.)
- 이 처리는 `src/datasets/audio_text_dataset.py::WavCapsDataset`이 `blacklists=[…]` 인자로 자동 수행.
  확인: `ds.n_dropped_blacklist == 15731`, `len(ds) == 92586`.

---

## 4. Clotho v2.1 (평가/dev)

Zenodo record **4783391** (직접 배포, 게이트·토큰 없음). curl `-C -`(resume) 권장 —
단일 urllib은 타임아웃이 없어 멈출 수 있다.
```bash
BASE=https://zenodo.org/api/records/4783391/files
mkdir -p data/clotho && cd data/clotho
for f in clotho_audio_development.7z clotho_audio_validation.7z clotho_audio_evaluation.7z \
         clotho_captions_development.csv clotho_captions_validation.csv clotho_captions_evaluation.csv \
         clotho_metadata_development.csv LICENSE ; do
  curl -L -C - --retry 20 --retry-delay 10 -o "$f" "$BASE/$f/content"
done
```
- 오디오 7z: development 4,541.6MB / validation 1,260.7MB / evaluation 1,249.7MB. **44.1kHz** → 16k 리샘플(추출 시 자동).
- 캡션 CSV 스키마 `file_name,caption_1,…,caption_5`. **dev 3,839 / val 1,045 / eval 1,045 클립**, 캡션 5개/클립.

### 4.1 추출 (py7zr 또는 7z)
```python
import py7zr
for s in ["development","validation","evaluation"]:
    py7zr.SevenZipFile(f"data/clotho/clotho_audio_{s}.7z","r").extractall("data/clotho")
# -> data/clotho/{development,validation,evaluation}/<file_name>.wav
```
- wav 파일명은 CSV의 `file_name`과 정확히 일치(공백 포함, 예: `Distorted AM Radio noise.wav`).
- `ClothoDataset(root="data/clotho", split="evaluation")` → eval **5,225행(=1045×5) / 1,045 클립** 확인.

---

## 5. 최종 검증 (두 서버에서 동일해야 함)
| 항목 | 기대값 |
|---|---|
| BEATs_iter3.pt | 361.5MB, 768-d, 12 layers, 496 tokens/10s |
| WavCaps 캡션 총수 | 108,317 |
| WavCaps 블랙리스트 후 | **92,586 클립** (dropped 15,731) |
| Clotho dev / val / eval 클립 | 3,839 / 1,045 / 1,045 |
| Clotho eval 데이터셋 행 | 5,225 (캡션 explode) |

샘플레이트(WavCaps·Clotho)와 추출 파일명은 추출 직후 1회 확인하고, 다르면 로더의 `_resolve`/
`_WaveformTransform`로 흡수. 두 서버의 BEATs_iter3.pt **sha256**을 맞춰두면 안전.

---

## 6. 서버별 역할 (참고)
- **다른 서버**: `aud_sep` (3.1, 별도 앵커) 먼저. 위 데이터 동일 셋업 필요.
- **이 서버**: `bl_raw` 앵커 재사용 조건(`aud_txtfix` 3.2 등) 먼저.
- 공통 전제: 두 서버가 **같은 WavCaps 92,586 클립 / 같은 Clotho split**을 써야 결과 비교 가능.
