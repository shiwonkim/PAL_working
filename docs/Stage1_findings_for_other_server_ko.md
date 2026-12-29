# Stage 1 — 상대 서버 공유: 검증 결과 및 수정 필요 사항

작성 2026-12-21 (이 서버 = `aud_sep` 담당 — 상대 서버가 `bl_raw` 앵커 재사용 담당).
대상: `Stage1_audio_data_setup.md`, `Stage1_handoff_answers.md`, `stage1_audio_port/`.

포팅은 완료했고 (`exp/audio` 브랜치), 스펙의 재현성 숫자는 **전부 독립 검증으로 일치**했다.
다만 **사실과 다른 기술 1건, 누락 1건, 서버 간 split이 깨질 수 있는 위험 1건**이 있다.
아래 ①만이라도 양쪽이 같이 처리해야 "같은 92,586 클립"이 실제로 보장된다.

---

## 0. 검증 일치 항목 (조치 불필요)

`as_final.json` / 블랙리스트 3종을 직접 받아 파싱해 대조했다.

| 스펙 기재값 | 독립 검증 | |
|---|---|---|
| `exclude_test_ac` AudioSet ids = 1,451 | 1,451 | ✅ |
| `exclude_ub8k_esc50_vggsound` = 15,510 | 15,510 | ✅ |
| 합집합 제거 15,731 | 15,731 | ✅ |
| 블랙리스트 후 학습 클립 **92,586** | **92,586** | ✅ |
| WavCaps 캡션 총수 108,317 | 108,317 | ✅ |
| 캡션 1개/클립 | `num_captions_per_audio: 1` | ✅ |
| BEATs 496 tokens / 10s | `patch=16` 역산 `62×8=496` | ✅ |

합집합 내역까지 분해해 두면: `test_ac ∩ data = 261`,
`ub8k_esc50_vggsound ∩ data = 15,510`, 둘의 교집합 `= 40`
→ `261 + 15,510 − 40 = 15,731`. (`test_ac`의 1,451개 중 AudioSet_SL에 실존하는 것은
261개뿐이고 나머지는 다른 소스 대상이다.)

포팅본 `WavCapsDataset` 스모크에서 `n_dropped_blacklist == 15731` 재확인.

`input_patch_size=16` 이 496에서 역산되므로, fp16 토큰 캐시 용량은
`92,586 × 496 × 768 × 2 B` = **65.6 GB** (오디오 쪽 1개 레이어 기준).

---

## ① 🔴 Split 레시피가 서버 간에 어긋날 수 있다 — 최우선

`Stage1_handoff_answers.md` Q1의 레시피는

> 블랙리스트 적용 후 남은 **92,586 클립** 리스트에 대해
> `perm = torch.randperm(N, generator=Generator().manual_seed(42))`,
> val = `perm[:2500]`, train = `perm[2500:]`

인데, 포팅본 `WavCapsDataset.__init__` 은 블랙리스트 드롭 **뒤에 파일 존재까지 확인**해서
없으면 그 행을 떨어뜨린다:

```python
ap = self._resolve(audio_dir, e["id"])
if ap is None:
    missing += 1
    continue
```

따라서 `self.df` 의 길이는 `92,586 − n_missing_audio` 다. **한쪽 서버에서 추출 실패나
파일 누락이 1개라도 생기면 `N` 이 달라지고, `randperm(N)` 이 통째로 달라져 train/val
split 전체가 어긋난다.** 두 서버가 "같은 92,586"을 쓴다는 전제가 조용히 깨진다.

**제안 (둘 중 하나로 통일):**

- **(A) 권장 — split을 missing 필터 이전에 고정.** 블랙리스트 적용 직후의
  `as_final.json` 순서 리스트(정확히 92,586개)에 대해 `randperm`을 돌려 val id 집합을
  확정하고, 그 다음에 파일 존재를 확인한다. 누락이 생겨도 **split 소속은 불변**이고
  차이는 "그 클립이 빠졌다"로 국소화된다.
- **(B) 누락 0을 강제.** `assert len(df) == 92586` 을 데이터셋에 넣어 추출 불완전이면
  바로 실패시킨다.

(A)+(B) 동시 적용이 가장 안전하다. 어느 쪽이든 **양쪽 서버가 같은 선택**을 해야 한다.
이 서버는 (A)+(B)로 구현할 예정이니, 다르게 갈 거면 알려달라.

추가로 `_resolve` 는 `.flac → .wav → .mp3` 순으로 찾는데, 두 서버의 추출 결과 확장자가
다르면 (한쪽 flac, 한쪽 wav) **파일은 같아도 디코딩 경로가 달라진다.** 추출 직후
확장자와 샘플레이트를 서로 보고하자.

---

## ② ❌ "전부 10초"는 사실이 아니다

`Stage1_audio_data_setup.md` §3.1 의 `108,317 클립, 캡션 1개/클립, **전부 10초**` 는
틀렸다. `as_final.json` 의 `duration` 을 전수 집계한 결과 (블랙리스트 적용 후 92,586 기준):

| 구간 | 클립 | 비율 |
|---|---|---|
| 정확히 10.0s | 71,154 | 76.85% |
| ≥ 9.9s | 82,575 | 89.19% |
| **< 9.9s** | **10,011** | **10.81%** |
| < 5.0s | 625 | 0.68% |
| **= 0.0s (손상)** | **5** | — |

min 0.0 / max 10.01128125. (`duration` 은 json 에서 **float** 이다 — 스펙은 `"10.0"`
문자열로 적어두었는데 실제 타입은 숫자다. 첫 레코드만 보면 10.0이라 그렇게 보인다.)

### 왜 중요한가

"전부 10초"를 전제하면 패딩 마스크를 만들지 않게 되는데, 실제로는 10.8%가 짧아서
`_WaveformTransform` 이 뒤쪽을 0으로 패딩한다. 그 무음 프레임이 **PAL 의 ASP/CAP
softmax 가중치를 그대로 받아** 해당 클립의 표현이 무음 쪽으로 희석된다. 0.0초짜리
5개는 전 구간이 무음이다.

BEATs 는 `forward_padding_mask` 로 토큰 레벨 마스크를 이미 계산하고, 이 repo 의 PAL
`forward(z, mask)` 는 이미 마스크를 받는다. 즉 **쓸 수 있는데 안 쓰고 있는 상태**다.

### 포팅본의 해당 지점

`BEATsFeatureExtractor.forward` 는 `padding_mask` 를 인자로 받아 내부에서 두 번
축소까지 하지만 **반환하지 않는다**:

```python
return {f"layer.{i}": feat.transpose(0, 1) for i, (feat, _) in enumerate(layer_results)}
```

`get_audio_features` 도 마스크를 저장하지 않아 캐시에 마스크가 없다.
(텍스트 쪽은 `load_or_build_text_mask` 로 `*_mask.npy` 사이드카를 따로 저장한다.)

**극성 주의**: BEATs 는 `True = 패딩`, 이 repo 의 `text_mask` 는 HF `attention_mask`
라 `True = 유효` 이고 PAL 은 `masked_fill(~mask.bool(), -inf)` 한다. 그대로 넘기면
유효 프레임이 전부 마스킹되어 attention 이 전멸한다. **반드시 반전**해야 한다.

**제안:** `audio_mask` 를 `text_mask` 와 동형으로 배선 (사이드카 저장 + `PreparedFeatures`
→ `_train_layer_pair` → `train`/`validate`). 신규 설계가 아니라 복제다.
마스크를 안 쓰기로 할 거면 적어도 **0.0초 5개는 드롭**하고, 짧은 클립 비율을
supplementary 에 명시해야 한다.

### 파생 ②-b: layer selection 의 mean pooling 도 마스크가 없다

`get_audio_features` 의 `pool_mode == "mean"` 은 `v.mean(1)` 이라 패딩 프레임까지
평균에 넣는다. §2.3 mutual-kNN 레이어 선택이 10.8% 클립에서 편향된다. 영향은 ②보다
작지만 원인이 같다.

---

## ③ ⚠️ 캡션 중복 12.1% — 스펙에 언급이 없다

블랙리스트 후 92,586행 중 **유일 캡션은 81,362개**, **11,224행(12.1%)이 중복**이다.
최빈값 (전체 108,317 기준): `"Music is playing."` **2,045회**,
`"Mechanisms are heard."` 217회, `"Background music is playing."` 202회.

WavCaps 캡션이 AudioSet strong label 로부터 ChatGPT 로 생성된 weak label 이라
짧고 일반적인 문장이 반복되는 구조적 결과다.

### 영향

`drop_duplicates` 는 **`image_path` 기준**이라 (`csa_trainer.py:119`,
`alignment_trainer.py:686-692`) 1클립=1캡션인 여기서는 **no-op** 이다. 즉 중복 캡션이
그대로 학습에 들어간다. batch 4096 이면 `"Music is playing."` 복사본이 배치당 기대값
약 90개이고, 이들이 **서로 in-batch negative 로 취급된다** — 정답을 오답으로 미는
false negative 다. InfoNCE 가 분리 불가능한 쌍을 억지로 밀어내게 된다.

코드 버그가 아니라 데이터 성질이므로 **방침 선택**이 필요하고, 양쪽 서버가 같은 선택을
해야 비교가 된다:

1. 그대로 둔다 (WavCaps 기반 선행연구 관행에 가까움)
2. 캡션 기준 dedup → **81,362 pair**
3. 중복이 심한 상위 캡션만 제거 (예: 100회 초과)

어느 쪽이든 supplementary 에 명시. 이 서버는 **1번(그대로)** 을 기본으로 두되
ablation 으로 2번을 재볼 생각인데, 기본값을 다르게 갈 거면 알려달라.

---

## ④ ⚠️ `clip_seconds` 가 캐시 키에 없다

`FeatureSpec` 은 `img_size` 를 modality `image` 일 때만 채우므로 audio 는
`img_size=None` → 접미사가 `train-none_layer-7` 로 끝난다. **`clip_seconds` 가
캐시 파일명에 반영되지 않는다.**

`clip_seconds` 를 10 → 20 으로 바꾸고 재추출하면 기존 캐시를 그대로 재사용해
**조용히 틀린 특징으로 학습**하게 된다. 10초로 고정 운용할 계획이면 당장은 문제가
없지만, `-c{clip_seconds}` 같은 태그를 넣어두는 편이 안전하다.
(바꾸면 양쪽 캐시 파일명이 달라지므로 같이 바꿔야 한다.)

---

## ⑤ 확인 요청: `feature_store.py` 의 bf16 변경

포팅 사본의 `feature_store.py` 에는 오디오와 무관한 변경이 하나 섞여 있었다:

```python
# 텍스트 token 캐시: float16 → bfloat16
# "fp16의 ±65504 범위가 Gemma3/MedGemma 류 large-activation LLM에서 inf가 되어
#  CLIP log_softmax를 NaN으로 만든다"
```

README 지침대로 **일단 포팅하지 않았다.** 다만 **세팅 일치가 목적이라면 이건 포팅해야
한다** — 그쪽이 Qwen2.5-0.5B 텍스트 특징을 bf16 으로 뽑고 이 서버가 fp16 으로 뽑으면
특징값 자체가 달라져 비교가 무의미해진다.

trade-off: fp16 범위 안의 값에 대해서는 **bf16 이 정밀도가 더 낮다** (가수 7bit vs 10bit).
decoder-only LLM 은 massive activation 이 알려져 있어 Qwen2.5-0.5B 도 범위 위험이
있을 수 있다.

**질문: Qwen2.5-0.5B 텍스트 추출을 bf16 으로 하고 있나?** 그렇다면 이 서버도 맞추겠다.
(권장: 범위 안전이 정밀도보다 중요하므로 bf16 으로 통일.)

---

## ⑥ 사소한 관찰 (조치 불요, 공유만)

- `get_text_features` 는 `loading_type` 속성이 있을 때만 `TXT_ONLY` 로 바꾸는데
  `AudioTextDataset` 에는 그 속성이 없다. 오디오 추출이 **먼저** 돌아 `transform` 이
  세팅된 상태에서 텍스트 추출을 하면 92,586개 오디오를 불필요하게 디코딩한다.
  (텍스트를 먼저 돌리면 `transform is None` 이라 경로 문자열만 흘러서 괜찮다.)
  추출 순서를 텍스트 → 오디오로 두거나 `loading_type` 을 추가하면 된다.
- `get_audio_features` 는 `set_transform_dataset` 대신
  `loader.dataset.transform = audio_transform` 로 직접 할당한다. `AudioTextDataset` 에는
  충분하지만 중첩 데이터셋(`.dataset`) 래핑에는 전파되지 않는다.
- `tgt_layer=n_layers-1` 로 `layer_results` 13개가 나오는 것 확인 (pre-block + 12블록).
  BEATs 는 `tgt_layer` 지정 시 **최종 `layer_norm` 을 적용하지 않으므로**,
  `layer.12` 는 `BEATs.extract_features()` 의 반환값과 정확히 일치하지 않는다.
  레이어 선택/토큰 특징 용도로는 자기일관적이라 문제 없지만, 마지막 레이어를
  `extract_features` 결과와 대조할 일이 있으면 유의.

---

## 요약 — 양쪽이 합의해야 할 4가지

| | 항목 | 이 서버 제안 |
|---|---|---|
| ① | split 계산 시점 (missing 필터 이전/이후) | **이전 + `assert len==92586`** |
| ② | 오디오 패딩 마스크 사용 여부 | **사용** (극성 반전 필수), 0.0초 5개 드롭 |
| ③ | 캡션 중복 12.1% 처리 | **그대로**(기본) + ablation |
| ⑤ | 텍스트 캐시 dtype | **bf16 으로 통일** |

①은 재현성에 직결되므로 다른 건 미뤄도 이것만은 먼저 맞추자.
