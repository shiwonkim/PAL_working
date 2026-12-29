# WavCaps(AudioSet-SL) × BEATs-iter3 × Qwen2.5-0.5B — ReLATE 정렬 인프라 구축 계획

작성일: 2026-12-21
대상: `exp/audio` (신규, `main`에서 분기 권장)
근거: 이 repo의 실제 확장 지점 + microsoft/unilm `beats/` 원본 소스 확인

---

## 0. 핵심 결론

**PAL(`src/models/alignment/pal.py`)은 수정 불필요.** token path가 `(B, T, D)` ×
`(B, T', D')`에 대해 모달리티 불가지(agnostic)이고, `forward(z, mask)`가 이미
masked softmax를 지원한다. T가 이미지 패치냐 오디오 프레임이냐를 구분하지 않는다.

Trainer / FeatureSpec / 캐시 / CLIP loss / retrieval 평가도 전부 그대로 쓸 수 있다.
**실제로 막히는 곳은 4개 seam뿐이다.**

| # | Seam | 현재 상태 | 필요한 일 |
|---|---|---|---|
| S1 | encoder 로더 | `load_lvm`이 timm 전용 + `torch.fx` 추적 | BEATs 래퍼 신규 작성 |
| S2 | 추출 루프 pooling | image 쪽은 `cls` / `none`만 | `avg` 분기 추가 (~10줄) |
| S3 | dataset | 이미지 caption 데이터셋만 | AudioCaps 데이터셋 + transform |
| S4 | 평가 | seg/grounding은 오디오 등가물 없음 | retrieval은 무료, ZS cls는 메타데이터 추가 |

전략은 **"오디오를 image 슬롯에 넣는다"**. 3번째 모달리티를 제대로 추가하는 리팩터는
`main`(논문 릴리스 트렁크) 전체를 건드리므로 하지 않는다. `pool_img` / `layer_img` /
`img_size`라는 이름이 거짓말을 하게 되지만, 그 비용이 모달리티 레지스트리 리팩터보다
훨씬 싸다.

---

## 1. BEATs 원본에서 확인한 사실 (추측 아님)

`microsoft/unilm/beats/{BEATs.py, backbone.py}` 직접 확인 결과:

### 1.1 레이어별 hidden state — 기본 API로는 못 꺼낸다

```python
# backbone.py
def extract_features(self, x, padding_mask=None, tgt_layer=None):
    layer_results = []
    if tgt_layer is not None:
        layer_results.append((x, z))        # embedding 단계
    for i, layer in enumerate(self.layers):
        x, z, pos_bias = layer(...)
        if tgt_layer is not None:
            layer_results.append((x, z))    # tgt_layer=None이면 아무것도 안 쌓임
        if i == tgt_layer:
            r = x; break
```

```python
# BEATs.py — layer_results를 그냥 버린다
x, layer_results = self.encoder(x, padding_mask=padding_mask)
return x, padding_mask
```

→ **`BEATs.extract_features()`는 마지막 레이어만 준다.** 전 레이어를 받으려면
`model.encoder.extract_features(x, padding_mask, tgt_layer=n_layers-1)`를 직접 불러야
하고, 그러면 `1 + 12 = 13`개 항목이 나온다 (index 0 = embedding).
HF의 `output_hidden_states` 규약과 인덱싱이 같아서 `layer_img`를 그대로 쓸 수 있다.

주의 2가지:
- `layer_results`의 텐서는 **time-major `(T, B, C)`** → `(B, T, C)`로 transpose 필요.
- `tgt_layer`를 주면 `extract_features` 안에서 **최종 `layer_norm`이 적용되지 않는다**
  (`forward`에서 `layer_norm_first and layer is None`일 때만 적용). 마지막 레이어를
  쓸 거면 수동으로 맞춰야 일반 `forward` 결과와 일치한다.

### 1.2 전처리 — torchaudio 필수

```python
def preprocess(self, source, fbank_mean=15.41663, fbank_std=6.55582):
    for waveform in source:
        waveform = waveform.unsqueeze(0) * 2 ** 15
        fbank = ta_kaldi.fbank(waveform, num_mel_bins=128, sample_frequency=16000,
                               frame_length=25, frame_shift=10)
    fbank = torch.stack(fbanks, dim=0)
    return (fbank - fbank_mean) / (2 * fbank_std)
```

- `torchaudio.compliance.kaldi.fbank` 하드 의존. **16kHz 고정**, mel 128, 25ms/10ms.
- 입력은 float [-1, 1] 파형 (내부에서 `2**15` 곱함).
- **`torch.stack` 때문에 배치 내 모든 클립의 샘플 길이가 같아야 한다** → 호출 전 패딩 필수.

### 1.3 패치 임베딩 — 토큰 수는 체크포인트를 열어봐야 안다

```python
self.patch_embedding = nn.Conv2d(1, self.embed, kernel_size=cfg.input_patch_size,
                                 stride=cfg.input_patch_size, bias=cfg.conv_bias)
# extract_features 내부
features = self.patch_embedding(fbank.unsqueeze(1))
features = features.reshape(B, C, -1).transpose(1, 2)   # (B, tokens, C)
features = self.layer_norm(features)
if self.post_extract_proj is not None:
    features = self.post_extract_proj(features)          # embed_dim -> encoder_embed_dim
```

`BEATsConfig`의 `input_patch_size` 기본값이 **-1**이다. 즉 소스에 iter3의 실제 값이
없다. **`torch.load(ckpt)['cfg']`에서 `input_patch_size`, `encoder_embed_dim`,
`encoder_layers`를 반드시 읽어서 확인할 것.** (기본값은 768 / 12지만 iter3에 대해
확인된 값이 아니다.)

10초 16kHz = 160,000 샘플 → kaldi `snip_edges=True` 기준 프레임
`1 + (160000-400)//160 = 998`, conv 입력은 `(B, 1, 998, 128)`.
패치 `P`일 때 토큰 수 = `floor((998-P)/P + 1) × floor((128-P)/P + 1)`.
P=16이면 `62 × 8 = 496` 토큰 — ViT-L의 257과 같은 자릿수라 메모리 설계가 그대로 간다.

### 1.4 패딩 마스크 — PAL과 극성이 반대

```python
def forward_padding_mask(self, features, padding_mask):
    ...
    padding_mask = padding_mask.view(B, features.size(1), -1).all(-1)
    return padding_mask
```

- 입력 `(B, num_samples)` bool, **True = 패딩**. 내부에서 프레임→토큰 레벨로 축소되고
  `extract_features`의 두 번째 반환값으로 나온다.
- **이 repo의 PAL은 반대다**: `text_mask`는 HF `attention_mask`(1 = 실제 토큰)이고
  PAL은 `masked_fill(~mask.bool(), -inf)`을 한다. 즉 **True = 유효**.
  → BEATs 마스크는 `~mask`로 뒤집어서 넘겨야 한다. 안 뒤집으면 유효 프레임이 전부
  마스킹되어 CAP attention이 전멸한다.

### 1.5 체크포인트 배포

README의 iter3 / iter3+(AS2M) 링크는 **OneDrive**다 (`1drv.ms`). wget/curl로 바로
못 받으므로 브라우저 수동 다운로드가 필요하다. HF 미러를 쓸 거면 가중치 해시를
원본과 대조할 것. vendor해야 할 최소 파일은 `BEATs.py`, `backbone.py`, `modules.py`
(MIT, 헤더 유지).

---

## 2. 환경

`structure` env 현황: **torchaudio / soundfile / librosa 전부 없음**, torch 2.1.2+cu118.

`structure`에 직접 설치하지 않는다 — open_clip이 timm을 올려 fx 추출을 깨뜨린 전례와
같은 종류의 리스크다. 권장:

```bash
conda create --clone structure -n pal_audio     # hardlink라 디스크 거의 안 먹음
conda activate pal_audio
pip install torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118 --no-deps
pip install soundfile                            # wav 디코딩
```

`torchaudio==2.1.2`는 `torch==2.1.2`와 정확히 짝이므로 `--no-deps`면 torch가 움직이지
않는다. 설치 후 **기존 COCO 캐시로 feature-extraction 스모크 1회**를 돌려
fx 추출이 멀쩡한지 확인하고 넘어간다.

---

## 3. 작업 항목

### S1. BEATs 로더 — `src/models/backbones/audio_models.py` (신규)

`load_lvm`과 **같은 계약**을 만족하는 `load_aem(name, clip_seconds, device)`:
반환 `(model, transform)`, `model(x)` → 레이어 순서가 보장된 dict
`{0: (B,T,D), 1: ..., 12: ...}`.

`create_feature_extractor`는 쓸 수 없다. BEATs의 layerdrop이
`if not self.training or (dropout_probability > self.layerdrop)`라는 데이터 의존
분기를 가져서 **torch.fx 추적이 실패한다.** 대신 얇은 `nn.Module` 래퍼:

```
preprocess(wav) -> fbank -> patch_embedding -> reshape/transpose -> layer_norm
  -> (post_extract_proj) -> encoder.extract_features(x, pad_mask, tgt_layer=L-1)
  -> layer_results를 (T,B,C) -> (B,T,C) transpose -> OrderedDict
```

`eval()` + `requires_grad_(False)`로 고정. 토큰 마스크는 `~pad_mask`로 뒤집어 함께 반환.

`FeatureStore.get_lvm`에 분기 한 줄 추가 (이름 prefix로 디스패치, 예: `beats:iter3`).

### S2. 추출 루프에 `avg` 추가 — `src/features/feature_store.py:get_image_features`

현재 `cls` / `none`만 있고 나머지는 `NotImplementedError`. BEATs에는 CLS 토큰이
없으므로 **layer selection(mutual-kNN)을 돌리려면 `avg`가 필요하다.** text 쪽
(`get_text_features`)의 masked-mean을 그대로 미러링:

```python
elif pool_mode == "avg":
    feats = torch.stack(list(lvm_output.values())).permute(1, 0, 2, 3)
    m = audio_mask.unsqueeze(-1).unsqueeze(1)
    feats = (feats * m).sum(2) / m.sum(2).clamp(min=1)
```

이건 이미지 경로에도 안전하다 (`pool_img`에 `avg`를 쓰는 기존 config 없음).

### S3. 데이터 — `src/datasets/wavcaps_dataset.py` (신규)

**AudioCaps(YouTube 재수집)를 버리고 WavCaps AudioSet-SL로 간다.** 이유는 §8에.

`CocoCaptionDataset` 패턴 복제. `df`에 `image_path`(= flac/wav 경로) / `captions`를
**같은 컬럼명으로** 둘 것 — 이미지 dedup, caption dedup
(`groupby("image_path").cumcount()`), 캐시 사이드카가 전부 이 이름에 의존한다.

- `__getitem__` → `(waveform_tensor, caption)`. transform이 "로드 → 16kHz 리샘플 →
  10초로 pad/crop → `(N,)` float"를 담당하고, `set_transform_dataset`
  (`src/utils/utils.py:164`)이 알아서 주입하므로 추가 배선은 없다.
- `ImageTextDataset.collate_fn`의 `torch.stack`을 타려면 고정 길이 필수 → 10초 고정.
- `LoadingType.TXT_ONLY` 반드시 지원. 텍스트 추출/마스크 빌드에서 오디오 디코딩을
  건너뛰는 경로이고, 없으면 텍스트 패스에서도 전부 디코딩한다.

등록 2곳: `data_utils.py:get_datasets`에 `elif dataset == "wavcaps_as"`, 그리고
`src/train.py:load_dataset`의 caption-dataset 튜플에 `"wavcaps_as"` 추가
(안 하면 `ImageTextDataset`으로 래핑돼 label-template 경로를 타고 깨진다).

#### 확정 수치 (`cvssp/WavCaps`, cc-by-4.0, non-gated)

`json_files/AudioSet_SL/as_final.json` (14.6 MB) 직접 파싱 결과:

| 항목 | 값 |
|---|---|
| 클립 수 | **108,317** (id 전부 유일) |
| `num_captions_per_audio` | **1** |
| 캡션 길이 | 평균 9.8단어, 중앙값 10, p95 16, 최대 25 |
| duration | 평균 9.87s, 89.47%가 ≥9.9s, **10.5%가 더 짧음** |
| 오디오 | `Zip_files/AudioSet_SL/` — `.z01`~`.z06` 각 5GB + `.zip` 3.65GB = **33.65 GB** |

**다운로드는 멀티파트 zip이라 그냥 unzip이 안 된다.** 7개 파일을 전부 받은 뒤
`zip -s 0 AudioSet_SL.zip --out merged.zip` 으로 합치거나 `7z x AudioSet_SL.zip`.
압축 해제 피크를 합쳐 약 67 GB 필요 (현재 `/home` 여유 1.8 TB, 사용률 91%).

#### 누출 블랙리스트 — WavCaps가 직접 제공한다

`json_files/blacklist/` 에 평가셋 오염 제거용 목록이 들어 있다. 교집합을 직접 계산:

| 블랙리스트 | AudioSet ids | 이 데이터와 교집합 | 적용 후 |
|---|---|---|---|
| `blacklist_exclude_ub8k_esc50_vggsound.json` | 15,510 | **15,510 (전부)** | **92,807** |
| `blacklist_exclude_all_ac.json` | 50,725 | 8,999 | (둘 다 적용 시 **85,232**) |

**(a) 경로에서는 `ub8k_esc50_vggsound` 를 반드시 적용한다** — ESC-50 / UrbanSound8K
평가를 쓰는데 학습셋에 같은 클립이 들어가면 zero-shot이 아니다. 적용 후 **92,807 pair**.

Clotho는 **Freesound 출신이고 우리는 AudioSet-SL만 쓰므로 구조적으로 겹치지 않는다**
(WavCaps의 FreeSound 서브셋을 쓰지 않는 한). 즉 Clotho용 별도 블랙리스트가 불필요하다.

AudioCaps 블랙리스트까지 적용하면 **85,232** 로, 본 논문의 COCO 82,783 과 거의 같은
예산이 된다 — matched-budget 비교를 하고 싶으면 이 조합이 매력적이다.

#### 주의 1: 캡션 중복 12.3% — false negative 문제

캡션 108,317개 중 **유일한 것은 94,965개뿐**이고 **13,352행(12.3%)이 중복**이다.
최빈값은 `"Music is playing."` 이 **2,045회**, `"Mechanisms are heard."` 217회.

`drop_duplicates`는 **`image_path` 기준**이라 (`csa_trainer.py:119`) 1클립=1캡션인
여기선 **no-op** 이다. 즉 중복 캡션이 그대로 학습에 들어간다. batch 4096이면
`"Music is playing."` 복사본이 배치당 기대값 약 90개이고, 이들이 **서로 in-batch
negative로 취급된다** — 정답을 오답으로 미는 false negative다. 이건 코드 버그가 아니라
데이터 성질이므로 선택이 필요하다:
1. 그대로 둔다 (WavCaps 기반 선행연구 관행)
2. 캡션 기준 dedup → 94,965 pair
3. 중복이 심한 상위 캡션만 제거
**측정 후 결정**하고, 어떤 쪽이든 supplementary에 명시한다.

#### 주의 2: 캡션이 사람이 아니라 LLM 생성

WavCaps 캡션은 ChatGPT가 AudioSet strong label로부터 생성한 **weakly-labelled** 문장이다
(arXiv:2303.17395). AudioCaps(사람 작성)로 학습한 논문과 직접 비교 금지, 서술도
"weakly-labelled"로 할 것.

### S4. 평가 — YouTube-free 스택 (경로 (a))

| 논문 task | 오디오 등가물 | 배포 | 비용 |
|---|---|---|---|
| Cross-modal retrieval | **Clotho** (v2.1 eval split) | Zenodo 직접 | **0** — `retrieval.py`는 임베딩만 봄 |
| Zero-shot classification | **ESC-50**, **UrbanSound8K** | GitHub / 직접 | 클래스·템플릿 메타데이터 추가 |
| Zero-shot segmentation | 없음 | — | 제외 |
| Phrase grounding | 없음 (temporal SED는 범위 밖) | — | 제외 |

셋 다 YouTube를 거치지 않아 **수집률·재현성 문제가 없다.** AudioCaps test(975 clips)를
공개 숫자 비교용으로 나중에 붙이고 싶으면 그때 `blacklist_exclude_test_ac.json`
(0.07 MB)만 추가로 적용하면 된다 — train의 1/51 규모라 수집이 하루 안쪽이다.

ZS 템플릿은 "a photo of a {}" 가 아니라 CLAP 계열의 "a sound of {}." /
"this is a sound of {}." 를 써야 한다. 템플릿 앙상블 로직
(`zero_shot_classifier.py`)은 그대로 재사용된다.

Clotho eval은 **클립당 캡션 5개**라 COCO Karpathy와 구조가 같다 → T2I retrieval에서
유일-클립 갤러리가 필요하다. PAL 경로는 `74873bb`로 main에 이미 있고, CSA를 baseline으로
붙이면 A 그룹의 `csa_trainer.py` T2I 수정이 필요하다.

### S5. 마스크 — **필요하다** (측정 완료)

duration 분포를 실측한 결과 마스크 없이 가면 안 된다:

| 구간 | 클립 | 비율 |
|---|---|---|
| 0.00s (손상) | 6 | 0.01% |
| 0.01 ~ 1s | 25 | 0.02% |
| 1 ~ 5s | 606 | 0.56% |
| 5 ~ 9s | 1,589 | 1.47% |
| 9 ~ 9.9s | 9,183 | 8.48% |
| ≥ 9.9s | 96,908 | **89.47%** |

블랙리스트 적용 후 92,807개 중 **10,038개(10.8%)가 9.9초 미만**, 0.00초짜리 5개.
10초로 제로패딩하면 그 클립들은 **무음 프레임이 CAP softmax 가중치를 받는다** — 짧은
클립일수록 표현이 무음에 희석된다. 10.8%는 무시할 수 없다.

따라서 **S5-(b): `audio_mask`를 `text_mask`와 동형으로 배선**한다. 신규 설계가 아니라
복제다 — BEATs가 토큰 마스크를 이미 반환하고(§1.4) PAL `forward(z, mask)`가 이미
받는다. `PreparedFeatures` → `_train_layer_pair` → `train`/`validate` 경로에서
`text_mask`가 지나가는 지점(약 25곳)을 미러링하면 된다.

**극성 반전을 잊지 말 것**: BEATs는 True=패딩, 이 repo는 True=유효(§1.4).

0.00초 클립 5개는 마스크로 못 구하므로 **데이터셋 구성 단계에서 드롭**한다.

### S6. 캐시 키 함정

`FeatureSpec.cache_suffix`는 modality가 `image`일 때 `-r{img_size}`를 붙인다.
오디오에서 `img_size`를 비우면 **클립 길이가 캐시 키에서 빠져 10초/20초 캐시가 충돌한다.**
v1에서는 `features.img_size`를 **클립 초 수로 재사용**하고 (`img_size: 10` → 접미사
`-r10`) config에 주석으로 명시한다. `load_aem`에는 `clip_seconds`로 전달.
장기적으로는 `FeatureSpec`에 모달리티 중립 `input_tag`를 두는 게 맞지만, 그건 `main`을
건드리므로 지금 하지 않는다.

---

## 4. 텍스트 쪽은 이미 풀려 있다

`configs/pal/vitl_qwen25/token_k512.yaml`이 Qwen2.5-0.5B 레시피를 그대로 갖고 있다
(2026-07-13 `a5281cc`). 재사용 포인트:

- `llm_model_name: "Qwen/Qwen2.5-0.5B"` — `load_llm`의 `AutoModel` +
  `output_hidden_states=True` 경로로 레이어별 hidden state가 나온다.
- `pool_txt: "last"` — decoder-only는 마지막 토큰만 전 시퀀스를 본다. `load_tokenizer`가
  `padding_side = "left"`로 두므로 마지막 위치가 진짜 마지막 토큰이다.
  **layer selection에만 영향**하고, token-level CAP은 전체 토큰을 쓴다.
- 단, **이 서버에는 Qwen 가중치도 캐시도 로그도 없다** (HF hub 캐시에
  `models--Qwen--*` 없음). 첫 실행 때 받아야 하고, `HF_HUB_DISABLE_XET=1` 필요.
- `encoder_layers` / `hidden_size`는 받은 뒤 config에서 확인할 것.

---

## 5. 실행 순서

0. ~~**worktree**: `git worktree add ../PAL_audio -b exp/audio main` + data/results 링크~~ **(완료)**
   — `PAL_working`의 미커밋 pathology 작업은 건드리지 않았다.
1. ~~**env**: `conda create --clone structure -n pal_audio`, torchaudio 2.1.2+cu118
   `--no-deps`, soundfile~~ **(완료·검증됨)** — torch 2.1.2 불변, timm fx 추출 정상,
   `ta_kaldi.fbank(10s)` → `(998, 128)` 로 §1.3의 프레임 수 998 확인됨
2. ~~**캡션/블랙리스트**: `as_final.json` + 블랙리스트 2종 다운로드 및 파싱~~ **(완료)**
   → `/home/shiwon/STRUCTURE/data/wavcaps/json/`
3. **오디오**: `Zip_files/AudioSet_SL/` 7개 파일(33.65 GB) 다운로드 → 멀티파트 결합 →
   해제. tmux 디태치 + DONE 마커. `HF_HUB_DISABLE_XET=1`.
4. **체크포인트**: BEATs iter3 수동 다운로드(OneDrive) →
   `python data_prep/inspect_beats_ckpt.py <ckpt>` 로 `input_patch_size` /
   `encoder_embed_dim` / `encoder_layers` 확정. **이 값 없이는 토큰 수·캐시 용량
   산정이 불가능하므로 여기서 막고 간다.**
5. **vendor**: `third_party/beats/{BEATs,backbone,modules}.py` + LICENSE (MIT)
6. **S1 래퍼** → 더미 10초 파형으로 레이어 수·토큰 수·dim을 §1.3 계산과 대조,
   마스크 극성 단위 테스트
7. **S3 데이터셋** — 블랙리스트 적용(→92,807), 0초 클립 드롭, `TXT_ONLY` 경로 포함 스모크.
   캡션 중복 처리 방침 결정(S3 주의 1)
8. **S5 audio_mask 배선** (text_mask 미러링)
9. **S2 `avg`** → pooled 추출 2회 → layer selection (BEATs 13 × Qwen 25 = 325쌍)
10. **token 추출** — GPU1 전용 (`CUDA_VISIBLE_DEVICES=1`), tmux 디태치, 캐시 shape 검증
11. **PAL 학습** — `configs/pal/beats_qwen25/token_k512_wavcaps.yaml`.
    `configs/pal/vitl_qwen25/token_k512.yaml` 베이스 + `token_level: true`, K=512,
    `pool_temperature: 0.03`, `structure_lambda: 0`, LR finder
12. **평가** — Clotho retrieval 먼저(무료), 그다음 ESC-50 / UrbanSound8K ZS

## 6. 브랜치

`exp/pathology`가 아니라 **`main`에서 `exp/audio`로 분기**한다. 오디오 트랙은 병리
전용 코드(BACH/PCam/WSSS/SICAP-seg/KEEP/HPA)를 하나도 필요로 하지 않는다.

단, `docs/paper_vs_followup_scope_ko.md`의 **A 그룹이 main에 올라간 뒤**에 분기하는 게
좋다. 특히 `src/train.py:build_eval_datasets` 복구와 `csa_trainer.py` T2I 수정은
오디오에서 CSA baseline을 돌릴 때 그대로 필요하다.

---

## 7. 열린 리스크

| 리스크 | 영향 | 대응 |
|---|---|---|
| iter3의 `input_patch_size` 미확인 | 토큰 수·메모리 산정 전부 | 5단계에서 cfg 덤프 (**추측 금지**) |
| BEATs 마스크 극성 반대 | 조용히 전멸 (CAP attention 0) | S1에서 반전 + 단위 테스트 |
| `tgt_layer` 지정 시 final layer_norm 미적용 | 마지막 레이어가 `forward`와 불일치 | 래퍼에서 수동 적용 후 대조 |
| 캡션 중복 12.3% (`"Music is playing."` ×2045) | in-batch false negative | S3 주의 1 — 측정 후 방침 결정·명시 |
| 멀티파트 zip 33.65 GB + 해제 | 피크 ~67 GB | `/home` 여유 1.8 TB (사용률 91%) — 해제 후 zip 삭제 |
| 캡션이 LLM 생성 | AudioCaps 학습 논문과 직접 비교 불가 | "weakly-labelled"로 서술 |
| BEATs 체크포인트가 OneDrive | 자동화 불가 | 수동 다운로드, 미러 쓰면 해시 대조 |

---

## 8. 왜 AudioCaps를 버렸나

초안은 AudioCaps(49,838 pair)를 YouTube에서 재수집하는 계획이었다. 다음 이유로 폐기했다.

1. **봇 차단**: 데이터센터 IP에 "Sign in to confirm you're not a bot"이 걸린다. 서버엔
   브라우저가 없어 `--cookies-from-browser`를 못 쓰고 쿠키/PO token을 따로 붙여야 한다.
2. **가용성 감소**: 2019년 데이터셋 × 2017년 AudioSet이라 삭제·비공개·지역제한이 누적.
   최근 보고 수집률이 80~90%대이고 계속 떨어진다.
3. **`--download-sections` 함정**: 포맷이 range 요청을 지원하지 않으면 조용히 전체
   스트림을 받는다.
4. **재현성 파괴 (결정적)**: 수집 시점마다 데이터가 달라 "AudioCaps 49,838 pair로
   학습"이라고 쓸 수 없다. 받은 4만 몇 개는 공개 숫자와 비교가 불가능하다.

WavCaps는 **오디오를 직접 배포**하므로 1~4가 전부 사라지고, 특히 4번이 해결된다 —
누가 받아도 같은 파일이다. 추가로 평가셋 누출 블랙리스트까지 공식 제공한다.

초안의 `data_prep/download_audiocaps.sh` 와 `audiocaps_*.csv` 는 선택적 경로
(AudioCaps test 975 clips만 수집)를 위해 남겨둔다. 학습에는 쓰지 않는다.
