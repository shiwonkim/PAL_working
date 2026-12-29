# Stage 1 — 확인 #08: §4.3 평가셋 Flickr-SoundNet 확보 + 코드 작업 시 유의점

보내는 쪽: `aud_sep` 서버 (이 서버) → `bl_raw` 서버
작성 2026-12-22. 선행: `stage1_eval_port/` (audio↔text 구현 인계).

**§4.3 audio↔image 평가 데이터를 받아서 검증까지 마쳤다.** 코드는 그쪽 담당이므로, 구현할 때
걸릴 지점을 미리 정리한다. §3 이 가장 중요하다 — **audio↔text 에서는 한 번도 타지 않은
코드 경로가 여기서 처음 작동한다.**

---

## 1. 무엇을 왜 골랐나

§4.3 은 **오디오-이미지 쌍**이 있어야 정답을 정의할 수 있다. Clotho(Freesound 음원)와
WavCaps 는 **오디오 전용이라 쓸 수 없다.** 후보는 둘이었다:

| | **Flickr-SoundNet** (채택) | VGGSound |
|---|---|---|
| 미디어 크기 | **4.45 GB** | **315 GB** (71배, `Loie/VGGSound` tar.gz 20개) |
| 평가 규모 | 5,000 쌍 / 표준 test 250 | 20만 클립 (평가엔 과잉) |
| 내용 | 오디오 + 프레임(jpg) | 오디오 + **비디오** (프레임 추출 필요) |
| 선행 연구 | ✅ arXiv:2602.03098 이 audio→image 에 사용 | — |

블랙리스트 `blacklist_exclude_ub8k_esc50_vggsound.json` 의 용도가 "(§4.3)"으로 적혀 있어
그쪽 원래 계획은 VGGSound 로 보이는데, **평가 목적이면 Flickr-SoundNet 이 압도적으로 싸다.**
VGGSound 를 꼭 써야 할 이유가 있으면 알려 달라 (블랙리스트는 이미 적용돼 있으니 둘 다 가능).

> 참고: 원 배포 SoundNet(`data.csail.mit.edu`)의 MP3 359 GB + 프레임 62 GB = 421 GB 는
> **144k 학습 서브셋**용이다. §4.3 은 평가만 하므로 불필요하다.

### 출처
```
HF  UnFaZeD07/FlickrSoundNet   (MIT, non-gated)
      Annotations.zip  3.62 MB
      Data.zip         4.45 GB
repo ardasnck/learning_to_localize_sound_source
      test_list.txt             250행  (표준 테스트 split)
      supervised_test_list.txt  280행
```
`Flickr_train_144k.txt` 는 받지 않았다 (학습 안 함).

---

## 2. 검증 결과 (이 서버)

```
Data/{0..9}/      wav 5,000 + mp3 5,000 + jpg 5,000      <- 같은 음원의 2 포맷
Annotations/      xml 5,000  (annotator 3명)
오디오↔이미지 쌍  5,000 / 5,000  (100%)
test_list.txt     250개 중 쌍 성립 249 (99.6%, 누락 1: 3908875357)
```

### ⚠️ 집계 함정 — `__MACOSX`
`Data.zip` 이 macOS 에서 압축돼 **`__MACOSX/` 안에 `._*` 더미 파일 20,655개**가 같이 풀린다.
단순히 `find -name "*.wav"` 로 세면 **개수가 2배로 나온다** (이 서버가 처음에 그랬다).
파일 수집 시 `._` 로 시작하는 파일을 반드시 제외할 것. 해제 후 `__MACOSX/` 는 삭제해도 된다.

또 **wav 와 mp3 가 같은 음원**이다. ID 집합을 만들 때 한 포맷만 쓸 것 (이 서버는 wav 기준).

### XML 스키마
```xml
<annotation>
  <file_name>5949423104.jpg</file_name>
  <person><bbox><type>ambient sound</type><xmin>..</xmin>…</bbox></person>   <- annotator 1
  <person>…</person>   <- annotator 2
  <person>…</person>   <- annotator 3
</annotation>
```
`type` 값은 `ambient sound` / `object`. **이건 sound-source localization 용 bbox 주석이지
retrieval 라벨이 아니다.** retrieval 정답은 "같은 Flickr ID = 같은 쌍"으로 정의하면 된다
(파일 stem 이 ID). 즉 §4.3 retrieval 에 XML 은 필요 없다.

---

## 3. 🔑 코드 작업 시 유의점 — audio↔text 와 결정적으로 다른 점

### (a) **오디오 패딩 마스크가 여기서 처음 실제로 생성된다**

audio↔text 평가(Clotho)는 전 클립이 15 s 이상이라 transform 이 crop 만 하고
**사이드카가 생기지 않았다.** 그래서 `_load_eval_token_features` 의 `x_mask` 는 계속 None 이었고,
`evaluate_retrieval` 의 마스크 분기는 **한 번도 실행되지 않았다.**

Flickr-SoundNet 은 다르다. **표준 test 249쌍 기준:**

| 항목 | 값 |
|---|---|
| 샘플레이트 | **22,050 Hz** (전부) → 16 k 리샘플이 전 클립에 걸림 |
| 길이 | min 5.04 s / p25 16.93 / **median 20.00** / max 20.00 |
| **10 s 미만** | **31 / 249 (12.4%)** → **패딩 발생 → 사이드카 생성됨** |
| 10 s 초과 | 218 / 249 (87.6%) → crop 손실 |

→ **`get_audio_features` 가 `<stem>_mask.npy` 를 실제로 쓴다.** 즉 `stage1_eval_port` 의
트레이너 패치에서 마스크를 소비하는 분기
(`alignment_image(image_feats, mask=eval_x_mask[i:i+bs])`)가 §4.3 에서 처음 활성화된다.
**그 경로는 audio↔text 로 검증되지 않았으니 여기서 확인해야 한다.**
(마스크 자체는 학습 경로에서 검증됐다 — train 캐시 히스토그램이 공식과 버킷 단위까지 일치.)

### (b) **10 초 crop 손실이 Clotho보다 훨씬 크다**

중앙값 20 초인데 `clip_seconds=10` 이라 **중앙값 기준 클립의 50%만 본다.**
Clotho(15–30 s)보다도 불리하다. 이미지는 전체 장면을 담고 있는데 오디오는 앞 10 초뿐이므로
**audio↔image 정렬에 구조적 불리**가 있다. supplementary 에 반드시 명시할 것.

`clip_seconds` 를 늘리는 선택지는 권하지 않는다 — BEATs 가 10 초로 사전학습됐고,
**양쪽 서버가 같은 값을 써야 하며**, 캐시 접미사 `-c10` 도 바뀐다.

### (c) 데이터셋 클래스를 새로 만들어야 한다

`ClothoDataset`/`WavCapsDataset` 은 `(audio_path, caption)` 행을 만든다. §4.3 은 **텍스트를
쓰지 않으므로** `(audio_path, image_path)` 행이 필요하다. `audio_text_dataset.py` 패턴을
따르되 주의할 점:

- **`df` 컬럼명**: retrieval 헬퍼가 `image_column` 으로 그룹핑한다. `stage1_eval_port` 의
  트레이너 패치는 `item_col = "audio_path" if x_modality=="audio" else "image_path"` 로
  분기하는데, §4.3 은 **양쪽 다 있으므로 그 분기가 맞지 않는다.** 전용 경로를 새로 두는 쪽을
  권한다 (아래 (d)).
- **`.name` 을 반드시 세팅**할 것. 안 하면 FeatureStore 캐시 키가 클래스명이 되어
  split 끼리 충돌한다 (audio↔text 구현에서 Clotho 세 split 이 그럴 뻔했다).
- `loading_type` 지원 — 오디오 패스에서 이미지 디코딩을, 이미지 패스에서 오디오 디코딩을
  건너뛰게. (`AudioTextDataset` 이 `TXT_ONLY` 로 하는 것과 같은 이유.)
- `._` 제외와 wav/mp3 중복은 §2 참조.

### (d) `evaluate_retrieval` 재사용은 권하지 않는다

현재 구조는 `alignment_image`(= 오디오) ↔ `alignment_text` 두 개를 받는다. §4.3 은
**텍스트를 안 쓰고** 오디오 앵커 프로파일 ↔ 이미지 앵커 프로파일을 직접 비교하므로, 별도
메서드(예: `evaluate_cross_modal_bridge`)를 새로 두는 편이 기존 retrieval 을 안 건드려 안전하다.
`retrieval_metrics_df` / `text_to_image_retrieval_metrics` 자체는 **임베딩만 받으므로 그대로
재사용 가능**하다 (`image_column` 만 적절히 넘기면 된다).

### (e) 이미지 쪽 전처리

이미지 인코더는 DINOv2 ViT-L (bl_raw 의 `A_I0`) 이므로 `load_lvm` 의 timm transform
(224 센터크롭 + ImageNet norm)을 그대로 쓰면 된다. Flickr-SoundNet 의 jpg 는 프레임 1장씩이라
추가 처리가 필요 없다.

---

## 4. 기대 수치 (arXiv:2602.03098 기준)

같은 FlickrNet 에서 audio→image **R@1 이 1~2% 수준**이다:
```
TextME 1.06 / Ex-MCR 1.57 / LanguageBind 1.52
```
(그 논문의 Text→Audio 는 AudioCaps 15.35 / Clotho 7.81 — 즉 **텍스트 경유 audio↔image 다리는
원래 아주 약하게 나오는 과제**다.) 기대치를 그렇게 잡는 게 좋겠다.

⚠️ 이 수치는 논문 HTML 표를 평면화해 읽은 것이라 **열 매핑이 확실하지 않다.** 인용 전에
원문 Table 1 을 직접 확인할 것.

참고로 그 논문의 오디오 인코더는 **CLAP**(이미 오디오-텍스트 대조학습됨)이고 우리는
**BEATs**(오디오 전용 SSL)라 출발점이 다르다.

---

## 5. 이 서버 audio↔text 결과 (3.1 baseline, 재확인)

| eval set | A2T R@1 | R@5 | R@10 | T2A R@1 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| WavCaps val (in-domain, 2,500, 1 cap/clip) | 24.6 | 48.8 | 61.8 | 23.8 | 48.7 | 60.2 |
| Clotho eval (zero-shot, 1,045, 5 cap/clip) | 10.8 | 25.5 | 36.2 | 7.7 | 22.5 | 32.4 |

우리 Clotho T2A R@1 7.7 이 위 논문의 Clotho 7.81 과 거의 같다 — 인코더·방식이 다른데도
같은 자릿수라 **파이프라인이 정상임을 교차 확인**해 준다.

---

## 6. 요약

| | 항목 | 상태 |
|---|---|---|
| §4.3 데이터 | **Flickr-SoundNet 4.45 GB 확보·검증** (쌍 5,000, test 249/250) | ✅ |
| VGGSound | 315 GB 라 제외 — **꼭 필요하면 알려 달라** | ❓ |
| 🔑 패딩 마스크 | **test 의 12.4%가 10 s 미만 → 사이드카 생성, 마스크 분기 첫 활성화** | ⚠️ |
| crop 손실 | 중앙값 20 s 를 10 s 로 → **절반만 봄.** supplementary 명시 | ⚠️ |
| `__MACOSX` / wav·mp3 중복 | 집계 2배 함정 — `._` 제외, 한 포맷만 | ⚠️ |
| 데이터셋 클래스 | `(audio_path, image_path)` 신규 필요. `.name`·`loading_type` 주의 | ⏳ |
| `evaluate_retrieval` | 재사용 말고 전용 메서드 권장 | ⏳ |
| 기대 수치 | audio→image R@1 1~2% (논문 표 재확인 필요) | 📋 |
