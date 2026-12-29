# `alignment_trainer.py` cherry-pick 기록 — 오디오 hunk만 이식

2026-12-21. 상대 서버(`bl_raw`)가 보낸 `stage1_audio_port/` 의 트레이너에서
**오디오 인프라 hunk 만** 골라 이식한 기록. 나중에 두 브랜치를 통합할 때 분류를
처음부터 다시 하지 말고 **이 기록을 재생**할 것.

동봉:
- `trainer_incoming_full.diff` — 받은 트레이너의 `main` 대비 전체 diff (26 hunk)
- `trainer_audio.patch` — 실제로 적용한 필터 패치 (18 hunk)

---

## 왜 통째로 받지 않았나

받은 파일은 `main` 대비 **+361 줄 / 465 줄 변경 / 26 hunk** 였는데, 그중 상당수가
오디오가 아니라 상대 서버의 **앵커 실험 인프라**였다 (`aud_sep` 3.1 별도 앵커,
`aud_txtfix` 3.2 앵커 freeze, center/whiten, WIP `anchor_similarity="ip"`).

이 서버는 **`aud_sep` 만 돌린다** (확정). 따라서 그 실험 코드는:
1. 여기서 **검증할 방법이 없다** — 돌리지 않는 경로는 틀려 있어도 멀쩡해 보인다
   (실제로 이번에 상대 서버의 flat-마스크 ×8 버그가 그렇게 몇 달을 갔다).
2. 오디오 인프라는 언젠가 `main` 승격 후보지만 **WIP 앵커 실험은 아니다.** 섞어 두면
   그때 다시 갈라야 한다.

---

## 분류 기준

hunk 별로 아래 마커의 등장 여부로 1차 분류하고, MIXED/OTHER 는 직접 읽어 판정했다.

```
AUDIO 마커: x_modality, aud_model_name, aud_ckpt, is_audio, get_audio_features,
            image_mask, img_mask, _dataset_name, audio, clip_seconds, layer_selection
EXPT  마커: _pool_anchor_vecs, _install_one_fixed, _install_fixed_anchor_set,
            fix_anchors, anchor_similarity, feature_transform, init_text_anchors_from,
            set_modality, load_alignment_layer, whiten, center
```

주의: 주석 문구에 `audio` 가 들어간 실험 hunk 가 있어 (hunk 13) 자동 분류만 믿으면 안 된다.

---

## 유지한 18 hunk (오디오 인프라)

| hunk | 위치 | 내용 |
|---|---|---|
| 1 | `PreparedFeatures` | `image_mask_{train,val}` 필드 (실제로는 **오디오** 패딩 마스크) |
| 2 | `__init__` | `self.x_modality`, `self.aud_model_name` |
| 3 | `compute_layer_alignment` | `layer_selection.seed` opt-in (시드 없으면 기존 전역 RNG → `main` 불변) |
| 4 | `_load_token_features_for_layer` | **모달리티 라우팅** — `is_audio` 분기로 `get_audio_features` 호출, `_dataset_name`, `_img_mask` |
| 5 | 〃 | 반환 dict 의 `img_mask_*` |
| 6–12, 16–17 | `prepare_features` | `layer_image_mask_*` init / `token_bundle` 대입 / `_apply_if_full` ×2 / valid 필터 |
| 22–25 | `_train_layer_pair`, `train`, `validate` | `image_mask` 파라미터 + `image_mask_batch` + `alignment_image(feats, mask=…)` |

## 제외한 8 hunk

| hunk | 내용 | 사유 |
|---|---|---|
| 0 | `load_alignment_layer` import | `aud_txtfix`(3.2) 전용 |
| 13 | `init_text_anchors_from` + `fix_anchors_modality` + `*_feature_transform` (80줄) | 앵커 실험. 주석에 `audio` 가 있으나 전부 실험 코드 |
| 14 | optimizer params 의 `requires_grad` 필터 | 비대칭 freeze 용. 모든 param 이 trainable 인 우리 런엔 no-op |
| 15 | `early_stopping_min_delta` | 오디오 무관. `EarlyStopping` 기본값을 `0` 으로 덮어쓸 위험 |
| 18 | `_frozen_text_anchors_ref` assert | `aud_txtfix` 전용 (hunk 13 의 변수에 의존) |
| 19 | `fix_anchors` 상호배타 검증 | 앵커 실험 |
| 20 | `_pool_anchor_vecs` 확장 / `_install_one_fixed` / `_install_fixed_anchor_set` (243줄) | 앵커 실험 본체 |
| 21 | `_install_fixed_anchor_set` 호출부 교체 | 〃 |

**hunk 20 주의**: `_pool_anchor_vecs` 는 **원래 `main` 에 있던 함수**다 (정의 + 호출 모두).
hunk 20 은 그것을 chunked/mask-aware 로 확장한 것이므로, 제외해도 `main` 버전이 그대로
남아 정의·호출 짝이 맞는다. (포팅 후 grep 으로 확인함.)

---

## 함께 받았으나 포팅하지 않은 파일

| 파일 | 판단 | 사유 |
|---|---|---|
| `src/models/alignment/pal.py` | **미포팅** | 추가분이 `anchor_similarity="ip"` / `set_feature_transform` / `set_anchors_from_data(normalize=)` 뿐이고 전부 제외한 실험 hunk 에서만 호출된다. 오디오가 PAL 에 요구하는 `forward(z, mask=None)` masked ASP 는 **이 서버 버전에 이미 있다** (실모델로 검증: 2.5초 클립 cos(masked, unmasked)=0.8753) |
| `src/models/backbones/text_models.py` | **미포팅** | Gemma3/MedGemma 분기. `transformers >= 4.50` 요구이나 이 서버 env 는 4.45.2. 오디오와 무관한 모델 패밀리 |
| `src/utils/checkpoint.py` | **포팅함** | `feat_mean`/`feat_whiten` 버퍼 사전 등록. **버퍼가 없으면 완전한 no-op** 이고, 없으면 그 버퍼를 가진 체크포인트(상대 서버에서 넘어오는 경우)가 strict load 에서 실패한다 → 공짜 보험 |

### 결과적으로 이 서버가 못 돌리는 것

`pal.py` 를 포팅하지 않았으므로 **center/whiten, `anchor_similarity="ip"`,
`fix_anchors_modality` 계열 ablation 은 이 서버에서 실행 불가**다. `aud_sep` 전용 운용이
확정이라 의도된 범위다. 필요해지면 `pal.py` + hunk 13/19/20/21 을 함께 가져와야 한다
(hunk 단위 적용은 `trainer_incoming_full.diff` 로 재생 가능).

---

## 통합 시 재생 방법

1. 상대 브랜치의 트레이너와 이쪽 `main` 조상 사이의 diff 를 뜬다.
2. 위 "분류 기준" 마커로 hunk 를 1차 분류하고, MIXED/OTHER 는 읽어서 판정한다.
3. 오디오 hunk 만 모아 `patch -p1 --fuzz=3` 로 적용한다 (`trainer_audio.patch` 가 예시).
4. 적용 후 `grep` 으로 제외 대상(`_install_fixed_anchor_set`, `init_text_anchors_from`,
   `fix_anchors_modality`)이 들어오지 않았는지 확인한다.

`image_mask` 명명은 `main` 승격 시 `input_mask` 같은 모달리티 중립명으로 정리하기로
합의되어 있다 (`pool_img` / `layer_img` / `img_size` 와 함께).
