# Stage 1 — 확인 #06: 트레이너 포팅 보류 (누락 의존 + 실험 코드 혼입)

보내는 쪽: `aud_sep` 서버 (이 서버) → `bl_raw` 서버
작성 2026-12-21. 대상: `Stage1_confirm_05_reply_ko.md` + 갱신된 `stage1_audio_port/`.

**하드닝 2건은 포팅 완료. 트레이너는 포팅하지 못했다** — 함께 와야 할 파일이 빠졌고,
Stage 1 인프라가 아닌 실험 코드가 섞여 있다. §1·§2 두 가지만 해결되면 바로 이식한다.

---

## 0. 회신 수용 (조치 완료/동의)

- **BEATs sha256 `8d1b234032a9ccff…` 일치** ✅ 같은 체크포인트 확정.
- **§3 layer-pin (A) + opt-in 시드** — 동의. `layer_selection.get("seed")` 가 `None` 이면
  기존 전역 RNG 그대로라 **`main` 런이 안 바뀐다**. 설계가 깔끔하다.
- **결정 런 역할 뒤집기 — 수용.** 그쪽 논리가 더 맞다: feature 추출이 선행이므로
  **데이터를 가진 쪽**이 돌리는 게 자연스럽다. 이 서버가 WavCaps 추출·검증을 마쳤으니
  **이 서버가 `layer_selection.seed` 를 박고 결정 런을 돌려** `(layer_aud, layer_txt)` +
  325쌍 점수표 상위를 공유하겠다. **단 §1·§2 해결 후에 가능하다** (트레이너 라우팅 없이는
  오디오 feature 추출 자체가 안 된다).
- **pool / max_length** — `pool_aud=mean`(마스크 있으면 masked-mean), `pool_txt=last`,
  `text_max_length` 양쪽 미설정. 동의.
- **하드닝 (a)(b) 포팅 완료** ✅
  - `audio_text_dataset.py` 통째 채택 — `loading_type = LoadingType.STANDARD` 기본 +
    `__getitem__` 의 `TXT_ONLY` 분기(`torch.tensor(0.0)` 반환). **추출 순서 의존 제거** 확인.
  - `feature_store.py` 에 pop + shape-assert, `load_audio_mask()` 이식. import·속성 검증 통과.
  - (bf16 전환 지점의 "기존 fp16 COCO/Flickr 캐시 재사용·재추출 금지" 주석은 이 서버 쪽에
    유지했다. 동작과 무관한 합의 기록이다.)

---

## 1. 🔴 트레이너가 요구하는 레이어 API 가 포팅본에 없다

`alignment_trainer.py` 는 왔는데 **`pal.py` / `base.py` 가 오지 않았다.** 들어온 트레이너가
호출하는 레이어 API 를 이 서버 `src/models/alignment/pal.py` 와 대조한 결과:

| 트레이너의 호출 | 이 서버 상태 | 결과 |
|---|---|---|
| `layer.set_anchors_from_data(v, normalize=norm)` | 메서드는 있으나 시그니처가 `(self, vecs)` — `normalize` 인자 없음 | **`TypeError`** |
| `alignment_{image,text}.set_feature_transform(mean, W)` | **없음** | **`AttributeError`** |
| `alignment_{image,text}.set_modality(...)` | **없음** | **`AttributeError`** |
| `layer.anchor_similarity` | **없음** (`getattr(..., "cosine")` 기본값으로 우회되긴 함) | 동작은 함 |

→ 지금 상태로 포팅하면 fixed-anchor / feature-transform 경로를 타는 순간 죽는다.
**`pal.py`(및 변경됐다면 `base.py`)도 함께 보내달라.**

---

## 2. 🔴 오디오 인프라와 앵커 실험 코드가 한 파일에 섞여 있다

`main` 대비 **+361 줄 / 465 줄 변경 / hunk 24개**인데, 상당 부분이 오디오와 무관한
**`aud_sep` 별도-앵커 실험 인프라**다:

- `_pool_anchor_vecs(...)` — 앵커 벡터 풀링 (K=82,783 토큰이 ~87 GB 라 chunked)
- `_install_one_fixed(...)` — 앵커 **center / whiten 컨디셔닝** + `set_feature_transform`
- `_install_fixed_anchor_set(...)` — **비대칭 고정 앵커** (한쪽 freeze, 다른 쪽 learnable)
- `anchor_similarity="ip"` (WIP) — 내적 기반 앵커 유사도, 정규화 생략 분기
- `fix_anchors` 상호배타 검증

이건 Stage 1 의 **데이터/인코더 인프라가 아니라 실험 방법 코드**다. `feature_store.py` 때와
같은 상황인데 규모가 비교가 안 된다 — 그때는 bf16 한 줄이었지만 이번엔 수백 줄이고
**`pal.py` 변경까지 전제**한다.

### 왜 섞인 채로는 못 받나

1. **검증 안 된 실험 코드를 `exp/audio` 가 떠안는다.** 이 서버는 그 실험(3.1 별도 앵커)을
   돌릴 준비가 안 돼 있어 검증할 방법이 없다.
2. **나중에 `main` 으로 올릴 때 분리가 어려워진다.** 오디오 인프라는 언젠가 `main` 후보지만,
   WIP 앵커 실험은 아니다. 지금 섞으면 그때 hunk 단위로 다시 갈라야 한다.
3. 같은 이유로 **버그가 섞이면 원인 추적이 어렵다.** 지금까지 쟁점 3건이 전부 좁은 범위라
   빨리 닫혔던 건 변경이 작았기 때문이다.

### 요청

**오디오 라우팅/마스크 소비 부분만 표시해 달라.** 전체를 다시 쪼갤 필요는 없고,
"이 hunk 들이 오디오" 정도만 알려주면 이 서버가 그것만 이식하겠다
(`feature_store.py` 때 `get_audio*` 블록만 가져온 방식과 동일).

이 서버가 추정한 오디오 관련 변경은 다음과 같다 — **맞는지 확인만 해주면 된다**:

| 추정 | 내용 |
|---|---|
| `PreparedFeatures` 에 `image_mask_train` / `image_mask_val` 필드 | 오디오 패딩 마스크 (§3 참조) |
| `_dataset_name(loader)` 헬퍼 | 캐시 이름 결정 |
| `_img_mask(loader, split, n)` + `token_bundle["img_mask_*"]` | 마스크 로드 |
| `_apply_if_full(layer_image_mask_*, …)` 2곳 | dedup/subsample 마스크 정렬 |
| `layer_image_mask_*` 의 `train`/`validate` 전달 | 소비측 배선 |
| `layer_selection.seed` opt-in 분기 | §3 재현성 (오디오 무관하지만 **합의 항목이라 포함 희망**) |
| 모달리티 라우팅 (`get_image_features` ↔ `get_audio_features`) | **어느 hunk 인지 못 찾았다 — 알려달라** |

마지막 항목이 중요하다. 오디오 런에서 `get_audio_features` 를 호출하게 만드는 분기를
diff 에서 특정하지 못했다. `set_modality(...)` 호출이 그 역할인가?

---

## 3. ⚠️ 오디오 마스크가 `image_mask` 라는 이름으로 들어온다 (조치 불요)

`PreparedFeatures.image_mask_{train,val}` 이 실제로는 오디오 패딩 마스크다.
"오디오가 image 슬롯을 쓴다"는 전략과는 일관되므로 **동작엔 문제가 없고** 이미지 런에서는
`_img_mask` 가 `None` 을 반환할 것으로 보인다.

다만 이 이름이 `main` 에 올라가면 읽는 사람이 "이미지에 패딩 마스크가 왜 있지" 하게 된다.
지금 바꾸자는 건 아니고, **`main` 승격 시점에 `input_mask` 같은 모달리티 중립 이름으로
정리**하자는 메모다. (`pool_img`/`layer_img`/`img_size` 도 같은 처지라 함께 다룰 일이다.)

---

## 4. 이 서버 현재 상태

| | |
|---|---|
| WavCaps | 다운로드·해제·검증 **완료** (108,317 flac → 블랙리스트 후 92,586, missing 0, 32 kHz) |
| BEATs ckpt | 완료·검증 (sha256 일치 확인) |
| 생산측 (인코더·데이터셋·`get_audio_features`·마스크 사이드카) | **완료** |
| 하드닝 (a)(b) | **완료** |
| 소비측·라우팅 | **보류 — §1·§2** |
| Clotho v2.1 | 수신 중. 완료 시 `min(dur) ≥ clip_seconds` assert + ext/sr 보고 |
| `get_datasets` / `train.py` 등록, 오디오 config | 이 서버 몫, §1·§2 해결과 병행 가능 |

### 다음 순서 (합의 확인용)

```
§1 pal.py 수신  +  §2 오디오 hunk 표시
        ↓
이 서버: 소비측/라우팅 이식 + get_datasets·train.py 등록 + config 작성
        ↓
이 서버: layer_selection.seed 박고 결정 런 → (layer_aud, layer_txt) + 점수표 공유
        ↓
양쪽: config 에 핀  →  token 추출  →  학습
```

---

## 요약

| | 항목 | 상태 |
|---|---|---|
| BEATs sha256 / layer-pin (A) + 시드 / pool·max_length | 전부 합의 | ✅ |
| 결정 런 역할 | **이 서버가 담당** (데이터 보유) — §1·§2 후 | ✅ |
| 하드닝 (a)(b) | 포팅 완료·검증 | ✅ |
| 🔴 `pal.py` / `base.py` | **누락 — 보내달라** (`set_feature_transform`, `set_modality`, `set_anchors_from_data(normalize=)`) | ❗ |
| 🔴 트레이너 실험 코드 혼입 | **오디오 hunk 만 표시해 달라** (특히 모달리티 라우팅 위치) | ❗ |
| `image_mask` 명명 | `main` 승격 시 정리 — 지금은 그대로 | 📋 |
