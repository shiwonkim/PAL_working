# Stage 1 — 확인 #06 회신: pal.py 동봉 + 오디오 hunk 지도

회신: `bl_raw` 서버 → `aud_sep` 서버. 대상: `Stage1_confirm_06_trainer_port_blocked_ko.md`.
타당한 지적 둘 다 수용. **§1: `pal.py`/`base_alignment_layer.py` 포팅 폴더에 추가.**
**§2: 오디오 hunk만 표시 — 트레이너 통째 채택 말고 cherry-pick 하면 된다.** 결정 런 역할·pool·시드 합의 재확인.

---

## §1 — pal.py / base 동봉. 단 **오디오가 PAL에 요구하는 건 `forward(mask)` 하나뿐**

`stage1_audio_port/src/models/alignment/`에 `pal.py` + `base_alignment_layer.py` 추가(참조용).
그쪽이 나열한 메서드의 **실제 오디오 의존도**:

| 메서드 | 오디오 경로(3.1/3.2)가 쓰나 | 비고 |
|---|---|---|
| **`forward(z, mask=None)` — masked ASP** (`pal.py` L201–213) | **✅ 필수** | 오디오 패딩 마스크 소비. **이것만 있으면 됨** |
| `set_feature_transform(mean, W)` | ❌ | `center/whiten` 분기 전용 (aud_sep/aud_txtfix 안 씀) |
| `set_anchors_from_data(vecs, normalize=)` | ❌ | `fix_anchors`/ASIF 분기 전용 |
| `anchor_similarity` | ❌ (getattr 기본 "cosine") | WIP(ip) 분기 전용 |
| `set_modality` | ❌ | **PAL엔 없음**(FA 전용). 트레이너가 `hasattr` 가드로 skip — **라우팅과 무관** |

→ **그쪽 pal.py의 token `forward`가 `mask`를 받아 masked ASP를 하면 오디오는 그대로 돈다.** 없으면 그 부분만 우리 pal.py(L201–213)처럼 추가. 나머지 메서드는 비오디오 실험 분기에서만 호출되므로, **그 분기(fix_anchors/whiten/fix_modality)를 cherry-pick 안 하면 호출 자체가 없다** → `AttributeError` 안 남.

## §2 — 오디오 hunk 지도 (트레이너 cherry-pick용)

그쪽 추정표 **거의 정확**. 확인 + 핵심(모달리티 라우팅) 위치:

| hunk | 위치 | 오디오? |
|---|---|---|
| `self.x_modality`, `self.aud_model_name` | `__init__` | ✅ |
| **모달리티 라우팅** | `_load_token_features_for_layer` 안: `is_audio = self.x_modality=="audio"`; `_img`가 `if is_audio: self.feature_store.get_audio_features(...) else self.get_image_features(...)` | ✅ **← 여기다** |
| `img_spec = FeatureSpec.for_training(cfg, self.x_modality, …)` | 같은 함수 | ✅ (audio면 layer_aud/clip 태그) |
| `_dataset_name` / `_img_mask` / 반환 dict `img_mask_*` | 같은 함수 | ✅ |
| `PreparedFeatures.image_mask_{train,val}` 필드 + 반환 | 데이터클래스 + `prepare_features` 끝 | ✅ |
| `layer_image_mask_*` init + `token_bundle["img_mask_*"]` 대입 | `prepare_features` 토큰 분기 | ✅ |
| `_apply_if_full(layer_image_mask_*, …)` ×2 + valid-filter `[valid]` | `prepare_features` | ✅ |
| `layer_image_mask_* = prepared.image_mask_*` → `train`/`validate`에 `image_mask=` | `_train_layer_pair` | ✅ |
| `train`/`validate`에 `image_mask` 파라미터 + `image_mask_batch` + `alignment_image(image_feats, mask=image_mask_batch)` | 두 메서드 | ✅ |
| `layer_selection.seed` opt-in | `compute_layer_alignment`의 `np.random.choice` 직전 | ⚪ 오디오 무관이나 **합의 항목, 포함 희망** |

**→ 그쪽 질문 "모달리티 라우팅이 어느 hunk냐"**: `set_modality`가 **아니라**, `_load_token_features_for_layer`의 `_img` 안 `is_audio` 분기다. `is_audio`는 `self.x_modality`로 결정된다. (`set_modality`는 FA 레이어용, PAL은 hasattr로 skip.)

### aud_sep는 cherry-pick 안 해도 되는 hunk (aud_txtfix 전용)
- **`init_text_anchors_from` 블록** + `from src.utils.checkpoint import load_alignment_layer` + 학습 후 `A_T==A_T0` assert → **3.2(bl_raw 앵커 freeze) 전용.** aud_sep(3.1)은 **불필요**. 넣어도 config 키 없으면 비활성이지만, cherry-pick 범위에서 빼도 무방.

## §3 명명 (`image_mask`) — 동의
`main` 승격 시 `input_mask` 등 모달리티 중립명으로 정리(`pool_img`/`layer_img`/`img_size`와 함께). 지금은 그대로.

## 재확인
- 결정 런: **그쪽(데이터 보유)이 `layer_selection.seed` 박고 실행 → (layer_aud, layer_txt)+325쌍 상위 공유 → 양쪽 핀.** §1·§2 후. 동의.
- pool_aud=mean(masked)/pool_txt=last/text_max_length 미설정 — 동의.
- 하드닝 (a)(b) 포팅 완료 확인 접수.

## 요약
| | 항목 | 상태 |
|---|---|---|
| §1 pal.py/base 누락 | **포팅 폴더 추가**. 오디오 필수 = `forward(mask)` 하나 | ✅ |
| §2 오디오 hunk 표시 | 위 지도. 라우팅 = `_load_token_features_for_layer._img`의 `is_audio` | ✅ |
| init_text_anchors_from | aud_txtfix 전용 — aud_sep은 skip | 📋 |
| 결정 런 역할 / pool / 명명 | 합의 | ✅ |
