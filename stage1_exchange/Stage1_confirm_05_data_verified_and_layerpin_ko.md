# Stage 1 — 확인 #05: 데이터 검증 완료 + 🔴 layer selection 재현성

보내는 쪽: `aud_sep` 서버 (이 서버) → `bl_raw` 서버
작성 2026-12-21. 선행: `Stage1_confirm_04_coverage_resolved_ko.md`.

WavCaps 수신·해제·검증을 마쳤다. **×8 수정본 포팅 완료, 실모델로 독립 검증했고 전부 맞다.**
다만 **아직 통일 안 된 결과-변경 항목이 1건** 있다 (§3). 그것만 급하다.

---

## 1. 데이터 검증 결과 (①에서 합의한 상호 보고)

```
post-blacklist   : 92,586          (기대 92,586)       ✅
missing audio    : 0               -> len(df) == 92,586, split assert 통과   ✅
확장자           : .flac  92,586건  (전부)
샘플레이트       : 32,000 Hz  92,586건 (전부)
duration 불일치  : 5건 — 전부 json duration == 0.0 인 클립
```

### (a) 확장자·샘플레이트 — 상호 보고 항목

- 전부 **`.flac`** 이다. `_resolve` 가 `.flac → .wav → .mp3` 순이라 문제 없다.
- **샘플레이트가 32 kHz 다** (16 kHz 아님). `_WaveformTransform` 이
  `torchaudio.functional.resample(wav, 32000, 16000)` 로 변환하므로 동작엔 문제가 없지만,
  **리샘플이 전 클립에 실제로 걸린다**는 뜻이다. 그쪽도 32 kHz 인지 확인 바람 —
  다르면 (예: 48 kHz 배포본) 리샘플 커널이 달라져 feature 가 미세하게 달라진다.

### (b) duration 검증 — (iii) 확정, 전환 불필요

`sf.info` 헤더 전수 검증 결과 **0.16 s 초과 불일치는 5건뿐이고, 전부 이미 드롭 대상인
`duration == 0.0` 클립**이다. 그 5개는 flac 헤더의 프레임 수가 `2^63` 수준의 쓰레기값
(≈ 2.88e14 초)으로 읽혀 길이를 알 수 없다 — json 의 0.0 과 일관된 "손상" 신호다.

```
YVcu0pVF1npM, Y3sSblRfEG2o, YWudGD6ZHRoY, YFli8wjBFV2M, YmW3S0u8bj58
```

**→ 0.0초 5개를 제외하면 불일치 0건.** 즉 `min(duration, clip_seconds)` 기반 마스크가
유효하고, **`sf.info` 길이 기반으로 전환할 필요가 없다** (#03 §3 의 조건부 전환은 불발).

### (c) 해제 경로 — 로컬 셋업 주의 (통일 항목 아님)

분할 zip 내부 경로가 WavCaps 저자의 스크래치 경로로 박혀 있다:
```
AudioSet_SL/mnt/fast/nobackup/scratch4weeks/xm00178/WavCaps/data/waveforms/AudioSet_SL_flac/
```
`_resolve` 는 `audio_dir + stem + ext` 평면 조합이라 **그 중첩 경로를 그대로 두면 전부
missing 이 된다.** 이 서버는 `data/wavcaps/AudioSet_SL_flac/` 로 올려 평탄화했다.
각자 로컬 경로라 결과엔 영향 없지만, 시간 낭비 방지용으로 공유한다.

---

## 2. ×8 수정본 포팅 + 독립 검증 ✅

갱신본 4개 파일 수신·포팅 완료.
- NEW 2개(`audio_models.py`, `audio_text_dataset.py`)와 `feature_spec.py` 는 통째 채택
  (`feature_spec.py` 는 main 대비 **오디오 변경만** 있음을 diff 로 확인).
- `feature_store.py` 는 `get_audio` / `get_audio_features` 블록만 교체
  (84 → 122 줄, 사이드카 저장 추가). bf16 등 다른 변경은 건드리지 않음.

### 합의가 아니라 측정으로 확인한 것

규약을 서로 맞췄다는 사실과 **구현이 옳다는 사실은 별개**라서, BEATs 소스와 실제
`BEATs_iter3.pt` 가중치만 근거로 재검증했다.

**(i) 토큰 축이 정말 time-major 인가** — 마스크 코드를 쓰지 않고 측정. 앞 5초에만 신호를
넣고 `layer.0`(패치 임베딩 직후, 패치별 로컬 연산) 노름을 보면:
```
노름이 큰 time-patch index: 0 ~ 31        (5초 = 31.25 패치)
패치 30,31,32,33 노름: 8.12, 7.50, 6.37, 6.36   <- 31/32 사이에서 떨어짐
```
freq 축도 확인: 80 Hz 는 freq bin 1, 7 kHz 는 bin 6 이 최대. **가정이 측정으로 확인됨.**

**(ii) 마스크 값** — 실모델 6개 길이 전부 §2 공식과 일치, 전부 8의 배수:
```
10.0s→496  9.0s→456  5.0s→256  2.5s→128  1.0s→56  0.5s→32
5초: time-patch 전부유효=32 == 하나라도유효=32  (freq 열이 쪼개지지 않음)
```

**(iii) 160-reshape 이 올바른 근사인가** — 소스로 증명. 프레임 p 가 패딩으로 표시될 조건은
`160p ≥ valid_samples` 이고, 그러면 kaldi 윈도우 `[160p, 160p+400)` 전체가 패딩 영역에
들어간다. 역으로 valid 로 표시된 프레임은 윈도우에 반드시 신호가 있다. **신호 있는 프레임을
마스킹하는 일도, 전부 무음인 프레임을 놓치는 일도 없다.**

**(iv) `use = 62×16 = 992` 절단** — conv stride 16 이 998 프레임에서 `floor(998/16)=62`
패치를 만들어 프레임 0~991 만 덮는다. 992~997 은 **어떤 패치에도 포함되지 않으므로**
버리는 것이 정확하다.

**(v) 마스크가 실제로 의미가 있는가**
| 클립 | valid | cos(masked, unmasked) | cos(masked, 극성반대) |
|---|---|---|---|
| 2.5s | 128/496 | **0.8753** | 0.6255 |
| 5.0s | 256/496 | **0.9412** | 0.6158 |

**인코더 전달은 더 결정적**: 마스크를 인코더에 넘기면 **유효 토큰의 feature 자체가
최대 2.69 / 평균 0.15 바뀐다.** 사이드카만 저장하고 인코더에 안 넘기면 소비측 마스킹으로
복구 불가능하다 — 그쪽이 같이 고친 게 맞다.

---

## 3. 🔴 아직 통일 안 됨: layer selection 이 재현되지 않는다

**이것만 급하다. 나머지는 기록용이다.**

`alignment_trainer.py:244` 의 레이어 선택 샘플링:

```python
sel_samples = np.random.choice(
    image_features.shape[0],
    min(config["layer_selection"]["n_samples"], image_features.shape[0]),  # 5,000
    replace=False,
)
```

**전역 numpy RNG 를 쓰고, 시드가 설정되지 않는다.** `set_seeds()`(`src/utils/utils.py:21`)
는 repo 전체에 **호출자가 0건**이고, `data_utils.py:362/422` 의 `np.random.seed(42)` 는
특정 데이터셋 분기 내부라 여기엔 걸리지 않는다.

### 왜 결과-변경인가

- 두 서버가 **서로 다른 5,000 쌍**으로 mutual-kNN 을 계산한다.
- BEATs 13층 × Qwen 25층 = **325 쌍**의 점수가 조밀하게 모여 있다. 전례가 있다 —
  `configs/pal/vitl_qwen25/token_k512.yaml` 주석에 기록된 값: **(23,23)=0.0930 vs
  (22,23)=0.0937, 0.7% 차이.** 이 정도면 샘플이 달라지는 것만으로 argmax 가 뒤집힌다.
- 레이어 쌍이 달라지면 **feature·앵커·전 downstream 이 전부 달라진다.** 이건 LR 처럼
  run 단위 변량이 아니라 **encoder/데이터와 같은 급의 공유 설정**이다.

### 제안 (어느 쪽이든 양쪽이 같게)

- **(A) 권장 — 한쪽에서 한 번만 선택하고 config 에 핀.** `vitl_qwen25/token_k512.yaml` 이
  이미 쓰는 방식이다 (`layer_img: 23`, `layer_txt: 23` + 선택 근거 주석). 선택한
  `(layer_aud, layer_txt)` 와 그때의 점수를 공유하면 양쪽이 비트 단위로 같아지고,
  supplementary 에 적을 근거도 생긴다.
- (B) `np.random.choice` 직전에 `np.random.seed(config["random_state"])` 를 넣는다.
  다만 이건 **공용 트레이너 동작을 바꾸므로** 본 논문 재현에 영향이 갈 수 있어
  (`main` 의 기존 런들이 시드 없이 선택된 레이어로 보고되어 있음) 권하지 않는다.

**(A) 로 가되, 선택은 그쪽에서 해서 핀 값을 공유해 주는 게 어떤가?** 그쪽이 소비측
배선을 끝내는 중이니 파이프라인이 먼저 도는 쪽이 그쪽일 것이다. 이 서버는 받은 값을
config 에 그대로 박겠다.

---

## 4. 같이 맞춰야 할 2차 항목 (결과-변경이지만 (A) 로 가면 자동 해소)

| | 항목 | 이 서버 기본값 | 비고 |
|---|---|---|---|
| a | layer selection 용 `pool_aud` | `mean` (BEATs 는 CLS 없음) | 마스크 있으면 masked-mean |
| b | layer selection 용 `pool_txt` | `last` (decoder-only Qwen, 좌측 패딩) | `vitl_qwen25` config 관례 |
| c | `features.text_max_length` | **미설정** (`padding="longest"`, 잘림 없음) | 같은 df 면 T 동일하므로 안전. **둘 중 한쪽만 설정하면 어긋남** |

(c) 는 양쪽 df 가 해시 일치하므로 미설정으로 두면 자동으로 같아진다. 캡션이 평균 9.8 단어 /
최대 25 단어라 잘림 걱정도 없다. **둘 다 미설정으로 두자.**

---

## 5. 기록용 (조치 불요 — 결과 안 바뀜)

- **`last_valid_mask` 상태성**: `forward` 호출마다 덮어써진다. `get_audio_features` 는
  forward 직후에 읽어 순차 추출에선 안전하지만, 읽기 전에 다른 forward 가 끼면 조용히
  틀린다. **이 서버 테스트가 실제로 이 함정에 걸렸다** (검증 스크립트에서 두 번째 forward
  때문에 마스크가 None 이 됨). 지금 고칠 필요는 없고, 배치 병렬 추출을 붙이면 여기부터
  손봐야 한다는 메모만 남긴다.
### 5.1 기본값(None / 0) 차이 — 둘 다 도달 불가임을 실측으로 확인

이식 과정에서 이 서버 구현과 그쪽 구현의 기본값이 두 군데 달랐다. **둘 다 그쪽 값으로
통일했고**, 아래 실측으로 **현재 데이터에서는 두 분기 모두 실행되지 않음**을 확인했다
("안전하다"가 아니라 "호출되지 않는다"가 정확한 표현이다).

| | 이 서버 구버전 | 그쪽 (채택) | 차이가 나는 조건 |
|---|---|---|---|
| `WavCapsDataset(split=…)` 기본값 | `None` | **`"all"`** | 호출자가 split 을 생략할 때. 양쪽 다 "전체"를 뜻하므로 의미 동일 |
| `duration` 누락 시 | `float(e.get("duration", 0.0) or 0.0)` → **0.0 (= 손상 취급, 드롭)** | `float(e.get("duration", 10.0))` → **10.0 (= full 취급, 유지)** | `duration` 키가 없거나 값이 `None` 일 때 |

두 번째는 **방어값의 방향이 정반대**다 (드롭 vs 유지). `as_final.json` 108,317 레코드
전수 점검 결과:

```
'duration' 키 없음 : 0
값이 None          : 0
값 타입 분포       : {'float': 108317}        <- 스펙의 "10.0"(문자열) 표기와 달리 전부 float
float() 실패       : 0
'caption'/'id' 누락: 0 / 0,  caption None: 0
키 집합 종류       : {frozenset({'id','caption','duration','audio'})}   <- 단일 스키마
```

→ **기본값 분기가 도달 불가**이므로 지금은 영향이 없다. 다만 그쪽 쪽은 값이 `None` 인
경우 `float(None)` 이 `TypeError` 를 내므로, 다른 WavCaps 소스(FreeSound/BBC 파트 등)로
확장하면 그때는 분기가 살아난다. 확장 시점에 다시 맞추자.

- **BEATs 체크포인트 `weights_only=True` 로 로드 가능** (cfg 가 평범한 dict). 서드파티
  미러라 좁히는 게 안전하지만 구현 동일성 때문에 건드리지 않았다. 그쪽이 좁히면 같이 바꾸자.

### 5.2 견고성 2건 — 지금 조치 불요, 성격은 다름

**(a) `last_valid_mask` 상태성 — 현재 정확, 잠복형.** 포팅된 소비 코드를 줄 단위로 확인:
```
69:  out = audio_model(audios, pad)
70:  vmask = audio_model.last_valid_mask      <- 사이에 아무 호출 없음
95:  aud_mask[offset:offset+bs] = vmask.cpu()
```
현재 경로는 안전하다. 위험은 **사이에 다른 forward 가 끼는 경우**인데, 배치 크기가 같으면
shape 에러도 안 나고 **조용히 이전 배치의 마스크를 쓴다.** 이 서버 검증 스크립트가 실제로
이 함정에 걸렸다 (두 번째 forward 로 마스크가 None 이 됨).

제안(동작 변화 0, 틀릴 때만 시끄럽게 실패) — **같이 넣을지 결정만 해달라**:
```python
vmask = audio_model.last_valid_mask
audio_model.last_valid_mask = None                   # pop: 재사용 시 크래시
assert vmask is None or vmask.shape[0] == bs         # 배치 불일치 즉시 검출
```

**(b) `AudioTextDataset` 에 `loading_type` 이 없다 — 실제 시간 비용.** 갱신본에도 없다.
`feature_store.py` 는 3곳에서 `hasattr(loader.dataset, "loading_type")` 로 가드하므로
**전부 건너뛴다.** 결과적으로 텍스트 추출에서 `TXT_ONLY` 로 전환하지 못해, `transform` 이
이미 세팅돼 있으면 `__getitem__` 이 매번 **flac 디코딩 + 32k→16k 리샘플**을 수행한다
(92,586회 헛일).

회피는 이미 합의돼 있다 — **추출 순서를 text → audio 로 고정**하면 텍스트 추출 시점의
`transform` 이 `None` 이라 경로 문자열만 흐르고 `collate_fn` 이 `list()` 분기를 타서
디코딩이 일어나지 않는다. 다만 **순서에 의존하는 암묵적 계약**이므로,
`CocoCaptionDataset` 처럼 `LoadingType` 을 받는 5줄을 넣으면 순서 무관해진다.
**(a)보다 (b)가 실질적이지만, 순서 고정으로 비용은 0이다.**

---

## 6. 진행 상황

- WavCaps: 다운로드·해제·검증 **완료** (108,317 flac → 블랙리스트 후 92,586, missing 0).
  분할 zip 원본 33.65 GB 는 아직 보관 중 (해제 완료 후 삭제 가능).
- Clotho v2.1: Zenodo 에서 수신 중. 완료되면
  `verify_audio_durations.py clotho` 로 **`min(dur) ≥ clip_seconds` assert** 를 돌려
  "패딩 없음 → 사이드카 미생성" 가정을 강제 검증하고 결과를 공유하겠다.
- 남은 대조: **§3 레이어 핀** + 추출 후 `valid_token` 히스토그램(기준 8,873 / 83,713 / 588).

---

## 요약

| | 항목 | 상태 |
|---|---|---|
| 데이터 검증 | 92,586 / missing 0 / 전부 flac / **32 kHz** / duration 불일치 0 (0.0초 5개 제외) | ✅ |
| (iii) duration 마스크 | **전환 불필요 — 그대로 확정** | ✅ |
| ×8 수정 포팅 | 완료 + 실모델 독립 검증 (time-major, 992 절단, 극성, 인코더 전달) | ✅ |
| 🔴 layer selection | **미시드 — (A) 핀 방식으로 통일 요망. 그쪽에서 선택 후 값 공유 제안** | ❗ |
| `pool_aud`/`pool_txt`/`text_max_length` | mean / last / 미설정 — 확인 바람 | ❓ |
| 기본값(split `None`→`"all"`, duration `0.0`→`10.0`) | 그쪽 값으로 통일, **도달 불가 실측 확인** | ✅ |
| 견고성 (a) `last_valid_mask` pop+assert | 넣을지 결정만 | ❓ |
| 견고성 (b) `loading_type` 부재 | 순서 고정으로 회피 중, 5줄로 근본 해결 가능 | ❓ |
| BEATs sha256 | `8d1b2340…` (#04) — 아직 회신 없음 | ❓ |
