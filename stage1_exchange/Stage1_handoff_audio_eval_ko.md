# Stage 1 — 핸드오프: 오디오 eval 구현을 aud_sep 서버에 위임

보내는 쪽: `bl_raw` 서버 → `aud_sep` 서버
작성 2026-12-22. 맥락: 우리 서버에서 3.2(`aud_txtfix`)·3.3c(`aud_txtcov`) 학습 완료,
image↔text forgetting까지 측정 완료. **오디오 eval(§4.1 audio↔text, §4.3 audio↔image)은
그쪽에서 구현**하기로 함. 아래는 그 작업에 필요한 전부.

---

## 1. 현재 `src/eval.py` 상태 — 오디오 경로가 **없음**

- 지금 `eval.py`는 **완전히 이미지 중심**이다. `x_modality=audio` 분기, 오디오 데이터셋
  로딩, 오디오 feature 추출, audio↔text / audio↔image retrieval이 **전부 미구현**.
- 학습 쪽(`src/train.py`)에는 이미 오디오 경로가 있다 (`load_audio_dataset`,
  `x_modality=audio` 분기). eval은 그걸 참고해 **대칭으로** 붙이면 된다.

### 구현해야 할 것 (제안)
1. `x_modality=audio`일 때 eval 데이터셋 = Clotho (+AudioCaps-text 있으면). 오디오 feature는
   `FeatureStore.get_audio_features`(이미 있음, BEATs + 마스크 사이드카)로 extract-or-load.
2. **audio↔text (§4.1)**: 오디오 앵커(= `alignment_image` 슬롯) + 텍스트 앵커로 K차원 프로파일
   → 공식 프로토콜 retrieval.
3. **audio↔image (§4.3)**: 아래 §3의 "혼합 로드"가 핵심. 이미지 앵커는 **bl_raw**, 오디오 앵커는
   3.x 체크포인트. 두 K차원 프로파일을 직접 비교.
4. 공식 retrieval 프로토콜을 그대로 쓸 것: `retrieval_metrics_df`(I2T, 캡션 5개 중 any-correct)
   + `text_to_image_retrieval_metrics`(T2I, 갤러리 dedup). (`src/evaluation/retrieval.py`)

---

## 2. 같이 보내는 `eval_py_ours_snapshot.py` — 우리 eval.py 스냅샷

- **base 대비 변경은 `--txt_ckpt` 플래그 하나(+21줄)뿐.** 나머지는 원본과 동일.
- **이걸 베이스로 오디오 경로를 올려 달라.** 그러면 나중에 eval.py를 두 서버에서 따로 머지할
  필요가 없다 (그쪽이 아직 eval.py를 안 건드렸다고 해서 이렇게 넘긴다).
- `--txt_ckpt`는 **opt-in**(안 주면 기존 동작과 100% 동일)이고, 우리 image↔text forgetting
  분석용이다. 오디오 라우팅과는 **건드리는 코드 구역이 달라**(인자 파서 + 체크포인트 로드 vs
  오디오 데이터셋/분기) 충돌 없음. **지우지 말고 그대로 둬 달라.**
- 적용 방식은 자유: 이 파일로 교체하거나, 아래 2-hunk만 그쪽 eval.py에 패치해도 된다
  (①`--txt_ckpt` add_argument ②체크포인트 로드 직후 `if args.txt_ckpt:` 오버라이드 블록).

---

## 3. 🔑 평가 시맨틱 — audio↔image "혼합 로드"

학습에서 **오디오가 image 슬롯**을 차지한다 → 3.x 체크포인트의 `alignment_image` = **오디오
앵커**, `alignment_text` = 텍스트 앵커. **이미지(DINOv2) 앵커는 3.x에 없다.**

- **audio↔text**: 3.x 체크포인트 하나로 완결 (`alignment_image`=오디오, `alignment_text`=텍스트).
- **audio↔image**: 이미지 앵커 `A_I0`는 **bl_raw 체크포인트**에서, 오디오 앵커는 3.x에서 로드해
  **각각 K차원 프로파일 → 직접 비교**. 평가 때 텍스트는 직접 안 쓴다(학습 때 공유 기준 역할).
  - 다리가 성립하는 근거: 이미지 앵커-k와 오디오 앵커-k가 **같은 텍스트 앵커-k**에 묶였기 때문.
    - **3.2 (freeze)**: A_T = A_T0 **정확히 동일** → 기준이 완전 공유 → 깨끗한 다리 (이상적).
    - **3.3c (cov)**: A_T ≈ A_T0 (drift 0.094σ) → 근사 공유. cov 페널티로 작게 눌러둔 것.
- `--txt_ckpt`와 똑같은 "두 체크포인트 혼합 로드" 패턴을 audio↔image에도 그대로 쓰면 된다
  (이미지=`--ckpt` bl_raw, 오디오=별도 인자).

---

## 4. 넘기는 산출물 (경로)

| 항목 | 경로 | 내용 |
|---|---|---|
| 3.2 체크포인트 | `results/stage1_ckpts/aud_txtfix_epoch125.pth` | `alignment_image`=오디오 앵커 (512×768, BEATs), `alignment_text`=A_T0 **동결** (512×896) |
| 3.3c 체크포인트 | `results/stage1_ckpts/aud_txtcov_epoch145.pth` | 오디오 앵커 (512×768) + A_T **cov-drift** (512×896) |
| bl_raw (이미지 앵커 출처) | `results/alignment-Qwen_Qwen2.5_0.5B-vit_large_patch14_dinov2.lvd142m-qwen25_token_k512_seed42/(23, 23)_nan_seed42/checkpoints/checkpoint-epoch321.pth` | `alignment_image`=A_I0 (512×1024 DINOv2), `alignment_text`=A_T0 (512×896) |
| Clotho 오디오 | `data/clotho/clotho_audio_{development,validation,evaluation}.7z` | **미해제** (dev 4.3G/val 1.2G/eval 1.2G, 크기검증 완료) + CSV/metadata는 이미 해제됨 |

⚠️ **체크포인트 경로 충돌 주의**: offline wandb면 `wandb.run.name=None` → 모든 오디오 런이
`results/alignment-...-None/(12, 23)_nan_seed42/checkpoints/`로 저장된다(알고리즘 무관, 버그).
그래서 우리는 라벨 붙여 `results/stage1_ckpts/`에 따로 보존했다. 그쪽도 **런마다
`WANDB_NAME=<이름>`을 주면** 폴더가 자동 분리된다.

---

## 5. 참고: 우리 쪽 결과 (맥락용, 그쪽 작업 아님)

- **image↔text forgetting**: baseline (A_I0, A_T0) mean R@1 **53.2%** → 3.3c 텍스트로 교체 시
  **52.9%** = **−0.3pp (노이즈 수준)**. cov 페널티가 원래 이미지↔텍스트를 거의 안 망가뜨림을 확인.
  (3.2는 텍스트 동결이라 forgetting 정확히 0.) 측정:
  `python -m src.stage0.retrieval_check --ckpts bl_raw --txt_ckpt results/stage1_ckpts/aud_txtcov_epoch145.pth --datasets coco,flickr`
- **핵심 미해결 질문**(= 그쪽 오디오 eval이 답할 것): 3.3c가 텍스트 앵커에 준 그 작은 자유가
  **audio↔text 정렬을 3.2보다 실제로 개선했나?** 그리고 **audio↔image 다리가 3.2/3.3c에서
  각각 성립하나?**

---

## 6. 마스크/레이어 규약 (재확인)

- 오디오 마스크 사이드카 `<stem>_mask.npy`, **True=valid**, duration 기반, **time-column ×8**.
- `layer_img=12`(BEATs 마지막 블록), `layer_txt=23`(Qwen), `clip_seconds=10`, `pool_aud=none`.
- 캐시 접미사 `-c10`, dtype: 오디오 float16, 텍스트 bfloat16.

질문 있으면 이 문서에 답으로 달아 달라.
