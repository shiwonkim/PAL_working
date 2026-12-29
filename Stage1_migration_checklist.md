# Stage 1 서버 이전 재료 목록

작성 2026-12-21. `Stage1_spec.md`를 기존 서버가 아닌 다른 서버에서 돌릴 때, 기존 DINOv2 + Qwen2.5-0.5B 실험에서 가져가야 하는 재료. 새로 세팅하는 것(BEATs, AudioCaps, Clotho, VGGSound)은 다루지 않는다.

경로와 파일 이름은 `results/followup_results.md`와 `results/prompt_transfer_results.md`에 적힌 것을 근거로 했다. **✅ 2026-12-21 기존 서버 세션이 실제 리포에 대조해 검증·교정함** (아래 "검증" 열). 체크리스트 초안의 추정 중 일부가 실제와 달라 고쳤다.

## 1. 반드시 옮길 것

| # | 재료 | 왜 필요한가 | 다시 만들 수 있는가 | 검증 (2026-12-21) |
|---|---|---|---|---|
| 1 | 학습과 평가 코드 전체 | 같은 ASP 풀링, InfoNCE, 검색 프로토콜을 써야 한다. 후속 실험에서 고친 부분과 `src/evaluation/retrieval.py` 포함 | 불가 | ⚠️ HEAD `fdfd1e0`이지만 **미커밋 수정 7개 핵심 파일**(`src/features/feature_store.py`, `src/models/alignment/pal.py`, `src/training/trainers/alignment_trainer.py`, `src/utils/checkpoint.py`, `src/models/backbones/{text,vision}_models.py`, `src/datasets/data_utils.py`) + **untracked `src/stage0/*`·스펙들**(총 59개 변경). **커밋 해시만으론 Stage 1 학습이 쓰는 바로 그 수정들을 놓친다 → 커밋하거나 working tree 통째로 tarball** |
| 2 | `bl_raw` 체크포인트 | 텍스트 앵커 `A_T0`와 이미지 앵커 `A_I0`의 출처 | 재학습해도 같은 값이 나오지 않음 | ❌ 경로 교정: **`results/fixtext_ckpts/` 아님.** 실제 = `results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-qwen25_token_k512_seed42/(23, 23)_nan_seed42/checkpoints/checkpoint-epoch321.pth` (경로에 공백·괄호 → 복사 시 따옴표). sha256 `f5ba9b577e9b48da8a3e…`. ✅ 안에 `alignment_text.anchors (512,896)`, `alignment_image.anchors (512,1024)`, **그 외 학습 파라미터 없음** → 3.2 freeze는 anchors만 |
| 3 | 그 체크포인트의 설정과 학습 로그 | `layer_img:23`, `layer_txt:23`, ASP τ=0.03, 손실 τ=0.05, `structure_lambda=0`, projector 없음, 토큰 처리를 그대로 맞추기 위함 | 불가 | ✅ **config는 체크포인트에 내장**(`ckpt['config']`) + `configs/pal/vitl_qwen25/token_k512.yaml`. 로그는 run 디렉토리의 `pipeline_bothlearn.log` 등 (체크리스트의 `logs/fixtext/run_*_seed42.log` 경로는 그대로는 없음). ⚠️ 내장 config의 `features.pool_txt='last'/pool_img='cls'`는 feature-추출 기본값 표기일 수 있어, 실제 3D-token 학습 입력과 맞는지 `token_k512.yaml`과 교차 확인 |
| 4 | COCO 학습 쌍 목록 | 이미지당 어느 캡션을 썼는지 | 코드로 재현 가능 | ⚠️ 독립 CSV 없음. **pair는 feature 캐시의 `dataframe`(image_path+captions)에 내장**되고 `CocoCaptionDataset`가 karpathy json에서 재생성. 캐시(5/7)를 옮기면 함께 따라옴 |

## 2. 옮기면 시간이 절약되는 것

| # | 재료 | 쓰이는 곳 (`Stage1_spec.md`) | 크기 (✅검증) | 안 옮길 때 필요한 것 |
|---|---|---|---|---|
| 5 | COCO train 캡션의 text layer-23 feature | 2.1 적합성 점검, 3.3 방향 보존 제약, 3.3c 2차 모멘트 행렬, 3.1b 텍스트 다리 | ❌ **45GB** (체크리스트 "작음" 오기. `Qwen_...CocoCaptionDataset-train-none_layer-23.npy`) | Qwen2.5-0.5B로 재추출 |
| 6 | COCO Karpathy test, Flickr30k 평가용 이미지와 텍스트 feature | 4.2 이미지 텍스트 유지 평가, 8절 재현 확인 | ✅ 이미지 13G + 2.5G (텍스트 별도) | 두 데이터의 원본 이미지와 캡션, DINOv2 가중치 |
| 7 | COCO train 이미지의 block-23 feature 캐시 (257 토큰 × 1024) | 3.3b replay에만 필요 | ⚠️ **41GB** (추정 ~87GB보다 작음. `vit_large_...CocoCaptionDataset-train-none_layer-23-r224.npy`) | COCO train 원본 이미지로 재추출 |
| 8 | 환경 정보 | 패키지 버전, 특히 transformers와 timm | ✅ **torch 2.1.2 / transformers 4.45.2 / timm 0.9.16** (Python 3.10, conda `structure`) | `pip freeze` 또는 환경 파일 |

7번은 처음 돌리는 3.1과 3.2에는 필요 없다. replay를 돌리기로 정해지면 그때 옮겨도 된다.

## 3. 옮길 필요 없는 것

- Qwen2.5-0.5B **base**(`Qwen/Qwen2.5-0.5B`, instruct 아님)와 DINOv2 ViT-L/14(`vit_large_patch14_dinov2.lvd142m`) 가중치. 공개 모델이라 다시 받는다. 이름과 판이 같아야 한다.
- 텍스트 고정 체크포인트(`tf_whiten_cap`, `tf_whiten_fps` 등)와 center/whiten 통계. Stage 1에서 쓰지 않는다.
- LLM 주입 실험의 산출물(읽기 사상, 프롬프트 전이 결과 등). Stage 1과 무관하다.

## 4. 옮긴 뒤 가장 먼저 할 확인

### 4.1 검색 수치 재현
새 서버에서 아무것도 학습하기 전에 `bl_raw`로 공식 프로토콜 검색을 돌린다. 아래 값이 그대로 나와야 한다.

| | COCO I2T | COCO T2I | Flickr I2T | Flickr T2I | 평균 |
|---|---|---|---|---|---|
| R@1 | 51.0 | 37.7 | 71.0 | 53.2 | 53.2 |
| R@5 | 79.5 | 67.1 | 93.7 | 80.6 | |
| R@10 | 87.8 | 78.0 | 96.9 | 87.9 | |

프로토콜: CLS 포함 257 토큰, 캡션 5개 중 하나라도 맞으면 정답, 갤러리 중복 제거. COCO 5,000 이미지 / 25,010 캡션, Flickr 1,000 / 5,000.

어긋나면 오디오 실험을 시작하지 않고 원인부터 찾는다.

### 4.2 텍스트 feature 일치
오디오 캡션은 기존 캐시에 없으므로 텍스트 feature는 새 서버에서 다시 뽑게 된다. COCO 캡션 100개를 새 서버에서 추출해 5번 캐시(또는 기존 서버에서 뽑은 값)와 비교하고 최대 절대 오차를 기록한다.

### 4.3 체크포인트 동일성
이미지 주입 실험은 기존 서버에서 계속 돈다. 두 서버의 `bl_raw` 파일 sha256이 같은지 확인하고 값을 `results/stage1_results.md` 머리에 적는다.

## 5. 이전 순서

1. 기존 서버 세션에 1절 "확인할 것"을 묻고 정확한 경로를 받는다.
2. 1번에서 4번, 5번, 6번, 8번을 옮긴다.
3. 4.1, 4.2, 4.3을 통과시킨다.
4. `Stage1_spec.md` 1절부터 진행한다.
5. 3.3b를 돌리기로 정해지면 7번을 옮긴다.
