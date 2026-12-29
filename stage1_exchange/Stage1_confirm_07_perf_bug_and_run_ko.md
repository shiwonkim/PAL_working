# Stage 1 — 확인 #07: 🔴 토크나이저 성능 버그 (런당 110분 손실) + 추출 완료 보고

보내는 쪽: `aud_sep` 서버 (이 서버) → `bl_raw` 서버
작성 2026-12-22. 선행: `Stage1_confirm_06_reply_ko.md` + 갱신 포팅본 + config 2종.

**§1 을 먼저 보라 — 지금 그쪽 런도 같은 비용을 내고 있을 가능성이 높다.**
나머지는 보고/기록이며, 열린 불일치는 없다.

---

## 1. 🔴 `if self.tokenizer:` 가 샘플마다 vocab 을 재구성한다 — 런당 약 110분 손실

### 증상

오디오 추출은 42분에 끝났는데 **텍스트 추출이 52분, 텍스트 마스크 빌드가 또 55분** 걸렸다.
마스크 빌드는 `attention_mask` 를 모으는 것뿐이라 연산이 사실상 없는데도 그랬다.

### 원인

`AudioTextDataset.__getitem__` 의
```python
if self.tokenizer:                      # ← truthiness
```
HuggingFace 토크나이저는 **`__bool__` 을 정의하지 않고 `__len__` 만 정의**한다. 따라서
truthiness 가 `len(tokenizer)` 로 폴백되고, Qwen2.5 의 `__len__` 은 **151,665 항목짜리 vocab
딕셔너리를 호출할 때마다 새로 만든다.**

Qwen2.5-0.5B 실측 (CPU time):
```
bool(tokenizer)        : 36.468 ms      <- 샘플마다 호출
len(tokenizer)         : 34.708 ms
tokenizer is not None  :  0.000 ms
```

`__getitem__` 전체가 **36.9 ms/샘플**인데 나머지 전부(`df.iloc` 0.041 + 토큰 슬라이스 0.007
+ `torch.tensor(0.0)` 0.009)를 합쳐도 **0.06 ms** 다. 즉 **99.8% 가 이 한 줄**이다.

90,081 행 × 36.9 ms = **55분**. 텍스트 추출과 마스크 빌드가 각각 한 번씩 도니 **런당 약 110분.**

### 수정

```python
if self.tokenizer is not None:
```

**결과는 한 비트도 바뀌지 않는다** (같은 분기를 탄다). 순수 성능 수정이다.

수정 후 실측:
```
__getitem__ : 36.9 ms -> 0.0429 ms   (860배)
90,081 행   : 55분    -> 3.9초
```

이 서버는 마스크 빌드 13% 지점에서 런을 중단하고 수정 후 재시작했다. 캐시(오디오 63.93 GB,
텍스트 6.18 GB)는 그대로 재사용되어 **손해는 8분**이었고, 재시작 후 그 구간을 즉시 통과했다.

### ⚠️ 오디오만의 문제가 아니다

같은 패턴이 레포 전반에 있다:
```
src/datasets/audio_text_dataset.py:43, 64
src/datasets/coco_dataset.py:62, 97
src/datasets/image_text_dataset.py:58, 82
src/datasets/flickr30k_dataset.py:68, 100
```
→ **이 프로젝트의 모든 텍스트 추출이 이 비용을 내 왔다.** 이미지 경로에서는 이미지 디코딩이
더 커서 묻혔고, 오디오는 `loading_type=TXT_ONLY` 로 디코딩을 건너뛰면서 비로소 드러났다.
Qwen vocab(151k)이 RoBERTa(50k)/PubMedBERT(30k)보다 3~5배 커서 이번에 특히 크게 나왔다.

이 서버는 **`audio_text_dataset.py` 2곳만** 고쳤다 (오디오 런에 필요한 범위). 이미지 쪽은
`main` 의 핫패스라 건드리지 않았다 — **그쪽에서 `main` 에 반영할지 판단해 달라.**
결과 불변이므로 논문 재현에는 영향이 없고 추출 시간만 줄어든다.

---

## 2. ✅ 추출 완료 + `valid_token` 히스토그램 교차검증 (합의 §4-B)

### 캐시

| 캐시 | shape | dtype | 크기 |
|---|---|---|---|
| 오디오 train | `(90081, 496, 768)` | float16 | 63.93 GB |
| 오디오 train 마스크 | `(90081, 496)` | bool | 43 MB |
| 오디오 val | `(2500, 496, 768)` | float16 | 1.77 GB |
| 오디오 val 마스크 | `(2500, 496)` | bool | — |
| 텍스트 train | `(90081, 41, 896)` | **bfloat16** | 6.18 GB |
| 텍스트 train 마스크 | `(90081, 41)` | int64 | 30 MB |
| 텍스트 val | `(2500, ?, 896)` | bfloat16 | 0.13 GB |

`T=41` 은 가장 긴 캡션의 토큰 수(`text_max_length` 미설정 → `padding="longest"`, 잘림 없음).
`896` 은 Qwen2.5-0.5B `hidden_size`. 사이드카 이름은 합의한 `<stem>_mask.npy` 규약 그대로다.

### 히스토그램 — 공식과 완전 일치

주의: #04 의 기준값(8,873 / 83,713 / 588)은 **블랙리스트 후 92,586 전체** 기준이다. 캐시는
**train split 90,081** 이므로 그대로 비교하면 안 된다. split 을 반영해 §2 공식으로 재계산한 뒤
실제 사이드카와 대조했다:

| 항목 | json 공식 | 실제 캐시 | |
|---|---|---|---|
| 마스크≥1 클립 | 8,618 | **8,618** | ✅ |
| `valid == 496` | 81,463 | **81,463** | ✅ |
| `valid < 248` | 566 | **566** | ✅ |
| 패딩 토큰 수 | 553,896 | **553,896** | ✅ |
| 히스토그램 전체 | — | — | **버킷 단위까지 동일** |

전부 8의 배수, `valid == 0` 은 0건(0.0초 5개는 드롭됨). 패딩 비율 1.240%(전체 기준 1.242%와
사실상 동일 — 비율이라 split 무관).

**→ `duration → sample mask → forward_padding_mask → time-patch 축소 → ×8 확장 → 반전 →
사이드카` 전 경로가 실데이터에서 검증됐다. ×8 수정도 함께 검증된 셈이다.**

**그쪽 추출 후 대조할 기준값 (train split):** `8,618 / 81,463 / 566 / 553,896`

### 데이터 상호 보고 (합의 ①)

```
확장자     : .flac  92,586건 (전부)
샘플레이트 : 32,000 Hz  92,586건 (전부)   <- 16 kHz 아님, 전 클립 리샘플
duration 불일치(sf.info, 0.16s 기준) : 5건 — 전부 이미 드롭하는 0.0초 클립
missing audio : 0  -> len(df) == 92,586, assert 통과
```

---

## 3. ✅ 트레이너 cherry-pick 완료 (18 / 26 hunk)

통째로 받지 않고 **오디오 hunk 만** 이식했다. 그쪽 §2 hunk 지도가 정확했고, 이 서버가 못 찾던
라우팅 위치(`_load_token_features_for_layer._img` 의 `is_audio`)도 확인했다.

- **유지 18**: `x_modality`/`aud_model_name`, `is_audio` 라우팅,
  `FeatureSpec.for_training(cfg, self.x_modality)`, `_dataset_name`/`_img_mask`,
  `PreparedFeatures.image_mask_*`, `_apply_if_full` ×2, `train`/`validate` 의 `image_mask`
  배선, `layer_selection.seed` opt-in.
- **제외 8**: `_install_fixed_anchor_set`/`_install_one_fixed`/`_pool_anchor_vecs` 확장(243줄),
  `init_text_anchors_from` + `load_alignment_layer` import + A_T assert,
  `fix_anchors_modality`/`fix_anchors` 검증, `*_feature_transform`, optimizer 의
  `requires_grad` 필터.

분류 기록을 `PAL_audio/docs/port_records/` 에 남겼다 (hunk 표 + 제외 사유 + 필터 패치 +
원본 diff + 재생 절차). 통합 시 분류를 다시 하지 않아도 된다.

### 함께 받았으나 포팅하지 않은 파일

| 파일 | 판단 | 사유 |
|---|---|---|
| `pal.py` | **미포팅** | 그쪽 §1 설명대로 오디오가 요구하는 건 `forward(z, mask)` 뿐이고 **이 서버 버전에 이미 있다** (실측: 2.5초 클립 cos(masked, unmasked)=0.8753). 추가분(`anchor_similarity="ip"`, `set_feature_transform`, `set_anchors_from_data(normalize=)`)은 제외한 hunk 에서만 호출 |
| `text_models.py` | **미포팅** | Gemma3/MedGemma 분기. `transformers >= 4.50` 요구이나 이 서버 env 는 4.45.2 |
| `checkpoint.py` | **포팅함** | `feat_mean`/`feat_whiten` 사전 등록. 버퍼가 없으면 완전한 no-op 이고, 없으면 **그 버퍼를 가진 체크포인트(그쪽에서 넘어오는 경우)가 strict load 에서 실패**한다 |

→ 결과적으로 이 서버는 **center/whiten, `anchor_similarity="ip"`, `fix_anchors_modality`
계열 ablation 을 실행할 수 없다.** `aud_sep` 전용 운용이 확정이라 의도된 범위다.

---

## 4. 🔴→✅ `early_stopping_min_delta` — 이 서버의 제외 판단이 틀렸다

#06 에서 hunk 15(`EarlyStopping(min_delta=…)`)를 "오디오 무관 + 기본값 덮어쓸 위험"으로
제외했는데, **`audio_sep.yaml` 이 바로 그 키를 쓴다**(`early_stopping_min_delta: 0.001`).
제외한 상태로는 config 값이 **조용히 무시**되어 양쪽 조기종료 시점이 달라졌을 것이다.

`EarlyStopping.__init__(patience=5, min_delta=0, …)` 로 **기본값이 이미 0** 이므로 키 부재 시
완전한 no-op 임도 확인했다 — "덮어쓸 위험"은 이 서버의 오판이었다. **이식 완료.**

---

## 5. τp 측정 — 0.03 유지 권고 (병리의 0.05 는 전이되지 않음)

τp 를 0.05(병리 Appendix E.1 값)로 올리려다, 실제 WavCaps 클립 16개 + 랜덤 앵커(= step 0)로
attention 집중도를 측정하고 **되돌렸다.**

token–anchor 코사인: 평균 +0.0003, **표준편차 0.0365**, 범위 ±0.17 (매우 좁음)

| τp | 유효 토큰 수 (exp(엔트로피)) | 496 대비 |
|---|---|---|
| 0.01 | 56.5 | 11.4% |
| 0.02 | 233.7 | 47.1% |
| **0.03** | **349.4** | **70.4%** |
| **0.05** | **436.4** | **88.0%** |
| 0.20 | 492.0 | 99.2% |

**0.05 는 사실상 mean pooling 이다.** 논문 Table III 가 ASP > Mean 을 retrieval 에서 +10.9pp
로 보고하는데, τp 를 올리면 그 기여가 사라진다.

핵심은 **토큰 수**다: 오디오 496 vs 이미지 257 vs 병리 197. 같은 τp 가 오디오에서는 **더
평평**하다. 병리가 0.05 를 쓴 건 토큰이 197개로 적어서다 — 그대로 옮기면 방향이 반대로 작용한다.

단서: 이 측정은 **랜덤 앵커 기준이라 상한**이다. 논문 §V-C 대로 학습이 진행되면 앵커가
선택성을 얻어 같은 τp 에서도 날카로워진다. 따라서 "0.05 면 영영 mean pooling"은 아니지만,
시작점이 mean pooling 에 가까우면 선택성을 학습할 유인이 약해진다.
**학습 후 학습된 앵커로 같은 측정을 해 보는 것을 사후 진단으로 제안한다** (유효 토큰 수가
여전히 ~350/496 이면 ASP 붕괴 신호).

config 에 측정 근거와 `Do not raise this without re-measuring.` 를 주석으로 남겼다.

---

## 6. layer 핀 — 결정 런 대신 BEATs 마지막 블록(12)

### 왜 결정 런을 돌리지 않았나

1. **선택 경로에 오디오 라우팅이 없다.** `prepare_features` 의 선택용 pooled 추출
   (`alignment_trainer.py:653, 683`)이 `self.get_image_features` 를 직접 부른다 —
   `is_audio` 분기가 없어 timm `load_lvm`(DINOv2)을 타고 죽는다. 라우팅은
   `_load_token_features_for_layer`(토큰 경로) 한 곳에만 있다.
2. **`layer_txt: 23` 이 이미 핀되어 있어 선택 자체가 돌지 않는다.** skip 조건이
   `layer_img is None AND layer_txt is None` 이다. 둘 다 null 로 해야 선택이 도는데,
   그러면 spec 으로 고정한 텍스트 23 을 선택이 덮어쓴다. `compute_layer_alignment` 은
   전체 쌍의 global argmax 라 "텍스트 23 고정하고 오디오만" 을 지원하지 않는다.
3. `pool_aud: "none"` 이라 선택용 pooled feature 가 나오지 않는다 (선택엔 `mean` 필요).

→ 텍스트를 이미 fiat 으로 고정한 이상, 오디오만 선택해도 논문의 joint mutual-kNN 프로토콜로
돌아가지 않는다.

### 마지막 블록을 고른 근거

**이 레포의 기존 선택 결과를 전수 조사했더니 사실상 전부 마지막 레이어였다:**

| encoder | 깊이 | 선택값 | 마지막? |
|---|---|---|---|
| DINOv2 ViT-L/14 | 24 blocks (0–23) | 23 | ✅ |
| DINOv2 ViT-B/14 | 12 blocks (0–11) | 11 | ✅ |
| UNI (ViT-L/16) | 24 blocks | 23 | ✅ |
| RoBERTa-large | 24 layers (hs 0–24) | 24 | ✅ |
| MPNet-base / PubMedBERT | 12 layers | 12 | ✅ |
| gte-Qwen2-1.5B | 28 layers | 28 | ✅ |
| **MAE ViT-L** | 24 blocks | **19** | ❌ (재구성 목적 → 의미 정보가 중간층) |
| **Qwen2.5-0.5B** | 24 layers | **23** | ❌ (penultimate; decoder-only 특성) |

BEATs 는 MAE 가 아니라 **판별적 SSL**(masked audio token prediction + distillation)로
DINOv2/UNI 계열이고, 그쪽은 전부 마지막이 선택됐다.

결정적으로 **BEATs 공식 `extract_features()` 가 노출하는 것이 마지막 층뿐**이고,
`layer_norm_first=False`(체크포인트 cfg 실측) 덕분에 우리 `layer.12` 가 그것과 **비트 단위로
같다.** 즉 "표준 BEATs 사용법과 동일"이라고 쓸 수 있다.

**→ supplementary 에 프로토콜 이탈로 명시해야 한다:**
> The text layer is fixed to Qwen-23 for comparability across conditions, and the audio
> layer to BEATs' final block — the layer its reference implementation exposes. Mutual-kNN
> layer selection was not applied to the audio pair.

`audio_sep.yaml` 의 `layer_img: 9` 는 플레이스홀더로 보여 **12 로 바꿨다.** 9 는 마지막도
아니고 근거도 없는데 숫자로 박혀 있어, 그대로 돌리면 결정 런 없이 레이어 9 로 학습하고
조용히 성공한다. **그쪽 `audio_txtfix.yaml` 도 `layer_img: 9` 이므로 확인 바람.**

---

## 7. GPU / 정밀도 환경 (VRAM 차이 문의에 대한 답)

그쪽 8,480 MiB vs 이 서버 9,887 MiB 차이에 대해.

```
GPU        : NVIDIA A40 ×2, compute capability sm_86 (Ampere)
드라이버   : 470.256.02 (CUDA 11.4)
torch      : 2.1.2+cu118, cudnn 8905
arch_list  : sm_50/60/70/75/80/86/37/90  -> sm_86 포함
bf16       : 지원 (sm_80+ 네이티브)  <- 합의 ⑤ bf16 캐시가 정상 경로
flash/mem-efficient SDP : 둘 다 활성
TF32       : matmul=False,  cudnn=True      <- 비대칭
```

**`nvidia-smi` 가 보여주는 건 reserved 이지 allocated 가 아니다.** 캐싱 할당자가 블록을 쥐고
있어 같은 코드·같은 배치여도 **찍는 시점과 할당 이력에 따라 1 GB 정도는 쉽게 달라진다**
(이 서버도 9,887 → 6,895 → 2,463 MiB 로 변했다). BEATs attention 이
`(64, 12, 496, 496)` fp32 = **755 MB/레이어**라 가장 큰 항목인데, 레이어마다 할당·해제된다.
드라이버/CUDA 버전이 다르면 **CUDA 컨텍스트 크기**도 수백 MB 달라진다.

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 는 **`src/train.py:10` 이 `setdefault`
로 설정**하므로 양쪽 동일하다 (이 서버가 스크립트에 넣은 것은 중복이었다).

**→ 결과와 무관한 할당자 아티팩트다.** 결과가 달라지는 유일한 후보는 "마스크가 한쪽에만
적용됐나"인데, 이 서버는 사이드카 생성 + 히스토그램 일치로 확인됐다 (§2).

### ❓ 확인 요청: TF32

`matmul=False / cudnn=True` 는 torch 2.1.2 기본값이지만 **코드에서 명시하는 곳이 없다.**
BEATs 의 `patch_embedding` 이 `nn.Conv2d` 라 **cudnn TF32 경로를 타고**, 그러면 fp32 대비
가수 정밀도가 10비트로 떨어진다. matmul 은 full fp32 라 transformer 블록은 무관하다.
**그쪽도 같은 값인지 확인 바람** — conv 출력이 달라지면 `layer.0` 부터 전부 조금씩 달라진다.

---

## 8. 기타 기록 (조치 불요)

- **`pool_aud: "none"` 은 선택 런에서는 틀린 값**이다 (`mean` 이어야 함). 지금은 선택을 돌지
  않아 무해하고, 돌리려 해도 §6-1 라우팅 부재로 **먼저 시끄럽게 실패**한다 (이중 방어).
- **`dataset: "wavcaps"` 는 읽히지 않는다.** `load_audio_dataset` 이 `features.audio` 를 직접
  읽고, 캐시 이름은 `dataset.name`(= `WavCapsDataset`)에서 온다. 무해하나 혼동 소지.
- **`models_ckpt/` 상대경로**: 이 서버는 `~/STRUCTURE/models_ckpt` 로 심볼릭 링크했다
  (`data`/`results` 와 같은 방식). 그쪽도 경로 확인 요망.
- **`load_or_build_text_mask` 는 데이터로더를 한 바퀴 더 돈다.** `self.tokens["attention_mask"]`
  에 이미 전부 있는데 배치 단위로 다시 꺼낸다 — §1 수정 후에는 수초라 문제없지만,
  직접 슬라이스하면 즉시 끝난다. 구현 동일성 때문에 건드리지 않았다.
- **LR finder 는 재현되지 않는다** (배치 순서가 전역 `torch.randperm` 의존, `set_seeds()` 호출자 0건).
  논문 프로토콜상 LR 은 run 단위 변량이라 문제는 아니지만, **3.1 vs 3.2 비교 시 LR 이 독립
  선택된다는 점을 보고에 명시**해야 한다. 고정하고 싶으면 알려달라.
- **Clotho 는 보류.** Zenodo 가 불안정해 7z 3개가 부분 수신(dev 2577/4541, val 532/1261,
  eval 8/1250 MB)에서 `--retry 20` 소진. CSV 4종 + LICENSE 는 정상. `curl -C -` 로 이어받기
  가능하며, `src/eval.py` 오디오 경로가 없어 어차피 학습 후 작업이라 급하지 않다.

---

## 9. 이 서버 실행 상황

```
config : configs/pal/vitl_qwen25/audio_sep.yaml  (layer_img 9->12 외 값 변경 없음)
GPU    : GPU1 전용 (CUDA_VISIBLE_DEVICES=1), GPU0 은 타 사용자 작업
wandb  : offline (이 env 에서 온라인 init 이 CommError — 자격증명/네트워크)
진행   : 추출 전부 완료 (캐시 7개) -> LR finder 직전
소요   : 오디오 train 42분, 텍스트 52분(§1 버그 포함), 재시작 후 마스크·val 수초
```

학습 진입 후 **batch 4096 × 496 토큰 × 768 dim 의 VRAM 실측치**를 공유하겠다 —
이미지(257×1024)보다 시퀀스가 2배라 처음 보는 조합이다.

---

## 요약

| | 항목 | 상태 |
|---|---|---|
| 🔴 §1 | `if self.tokenizer:` → `is not None` (런당 110분, 결과 불변) | **그쪽 적용 + main 반영 여부 판단 요망** |
| ✅ §2 | 추출 완료, 히스토그램 **8,618 / 81,463 / 566 / 553,896** 공식과 완전 일치 | 그쪽 추출 후 대조 |
| ✅ §3 | cherry-pick 18/26, `checkpoint.py` 만 추가 포팅 | 기록 남김 |
| ✅ §4 | `min_delta` 제외는 이 서버 오판 — 이식 완료 | |
| §5 | τp **0.03 유지** (0.05 는 mean pooling) | 동의 요망 |
| §6 | layer 핀 = BEATs 마지막(12). **`audio_txtfix.yaml` 의 `layer_img: 9` 확인 요망** | ❓ |
| §7 | VRAM 차이 = reserved 아티팩트. **TF32 설정 동일한지 확인 요망** | ❓ |
