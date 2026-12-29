# Stage 1 오디오 인프라 — 포팅 사본

다른 서버로 가져가 포팅하기 위한 파일 사본. 저장 위치(이 서버): `PAL_working`.
답변 근거는 `../Stage1_handoff_answers.md`, 데이터 획득은 `Stage1_audio_data_setup.md`(이 폴더에도 복사됨).

전부 기존 `vision_models.load_lvm` 계약을 미러링해서 포팅은 간단하다 (층별 토큰 dict 반환 + `num_prefix_tokens` + path→tensor transform).

---

## A. NEW 파일 — 그대로 복사하면 됨 (drop-in)

| 경로 | 내용 |
|---|---|
| `src/models/backbones/audio_models.py` | `load_audio_encoder(ckpt, device, clip_seconds=10)` — BEATs 로더. 층별 `{layer.0..12}` 각 `(B,T,D)`, `layer.0`=pre-block 임베딩, `layer.{i+1}`=block i, `num_prefix_tokens=0`(CLS 없음). transform=path→16k mono→10s crop/pad. finetune판이면 `raise`. |
| `src/models/backbones/beats/` | vendored BEATs (microsoft/unilm, MIT). 형제 import를 상대 import로 패치 완료(`from .backbone import …`). fairseq 불필요. |
| `src/datasets/audio_text_dataset.py` | `AudioTextDataset` + `ClothoDataset`(5캡션→행 explode) + `WavCapsDataset`(블랙리스트 자동 dedup). 행=`(audio_path, caption)`, retrieval은 `audio_path`로 그룹핑. |

## B. MODIFIED 기존 파일 — 아래 **추가분만** 네 버전에 이식 (통째 덮어쓰지 말 것)

이 서버의 `feature_store.py`/`feature_spec.py`에는 다른 미커밋 변경도 섞여 있으니, 전체 복사 말고 아래 블록만 포팅.

### `src/features/feature_spec.py` — 딕셔너리 2줄에 `audio` 추가
```python
_POOL_KEY  = {"image": "pool_img",  "text": "pool_txt",  "audio": "pool_aud"}
_LAYER_KEY = {"image": "layer_img", "text": "layer_txt", "audio": "layer_aud"}
```
(`_build`/`for_training`/`for_retrieval`은 수정 불필요 — `FeatureSpec.for_training(cfg, "audio")`로 바로 됨. audio는 `needs_mask=False`, `img_size=None`.)

### `src/features/feature_store.py` — import 1줄 + 메서드 2개
1) import 추가:
```python
from src.models.backbones.audio_models import load_audio_encoder
```
2) `get_lvm` 바로 뒤에 `get_audio` 추가, `get_image_features` 바로 뒤에 `get_audio_features` 추가,
   그리고 `load_audio_mask`(마스크 사이드카 로더) 추가. 본문은 이 폴더 `feature_store.py`에서 복사.

### `src/training/trainers/alignment_trainer.py` — 소비측 마스크 배선 (audio가 image-side)
`x_modality`로 image-side를 audio로 라우팅 + 오디오 패딩 마스크를 **text_mask와 대칭**으로 흘린다.
포팅할 추가분(이 폴더 파일에서 해당 블록만):
- `__init__`: `self.x_modality = features.get("x_modality","image")`, `self.aud_model_name = features.get("aud_model_name", lvm_model_name)`.
- `_load_token_features_for_layer`: img-side spec을 `FeatureSpec.for_training(cfg, self.x_modality, …)`로, `_img`가 audio면 `get_audio_features` 호출, `_img_mask`로 사이드카 로드 → 번들에 `img_mask_train/val` 추가.
- `prepare_features`: `layer_image_mask_train/val`를 번들에서 받아 **subsample/dedup/valid-filter를 image_features와 lockstep**으로 (text_mask 처리와 동일 지점마다).
- `PreparedFeatures`: `image_mask_train/val: Optional = None` 필드.
- `_train_layer_pair` → `train`/`validate`: `image_mask=` 전달, 배치해서 `alignment_image(image_feats, mask=image_mask_batch)`.
- 소비 규약: 마스크 `None`(사이드카 없음=Clotho 등) → `mask=None`으로 PAL에 흘러 마스킹 없음(에러 아님). `x_modality` 기본 "image"면 **image–text 경로 완전 불변**.
- ⚠️ 이 파일은 오디오 외 변경도 섞여 있으니 **위 블록만 이식**(통째 덮어쓰기 금지).
- 아직 미반영(다음 작업): eval 경로(`evaluate_retrieval` §4.1 audio-text / zero-shot)의 x_modality 라우팅 + Stage1 config.

### `src/train.py` — 오디오 데이터셋 분기 (aud_sep·aud_txtfix 공유)
`x_modality=="audio"`면 WavCaps train/val 로더를 만든다 (이미지 경로 불변). 포팅 추가분:
- import `AudioTextDataset, WavCapsDataset`.
- `load_audio_dataset(config, batch_size, num_workers)`: `config["features"]["audio"]`에서 `captions_json`/`audio_dir`/`blacklists`/`val_size`/`seed`/`expect_n`를 읽어 `WavCapsDataset(split="train"/"val")` + `AudioTextDataset.collate_fn` DataLoader. transform/tokenizer는 feature 파이프라인이 나중에 설치(이미지 경로와 동일). 학습 split만 — eval(Clotho/AudioCaps)은 src/eval.py에서.
- main(): `x_modality=="audio"`면 `load_audio_dataset`, 아니면 기존 `load_dataset`.

### `alignment_trainer.py` 추가분 2건 (위 "소비측" 외)
- **bl_raw 앵커 freeze (aud_txtfix 3.2 전용)**: `training.init_text_anchors_from: <bl_raw ckpt>` 설정 시 bl_raw `alignment_text`를 `load_alignment_layer`로 로드→`load_state_dict`로 A_T0+transform 통째 복사→**텍스트 전 파라미터 freeze**. 학습 후 `A_T==A_T0` assert. 미설정이면 random init(=**aud_sep 불변**). `fix_anchors`/`fix_anchors_modality`와 동시 금지. import에 `load_alignment_layer` 추가.
- **opt-in layer-selection 시드**: `layer_selection.seed` 설정 시 `np.random.default_rng(seed).choice`, 미설정이면 기존 전역 RNG(main 불변). 서버 간 layer-pin 결정 런 재현용.

## C. 필요한 config 키 (`features`)
```yaml
features:
  aud_ckpt: models_ckpt/beats/BEATs_iter3.pt   # SSL 체크포인트 경로
  clip_seconds: 10.0
  layer_aud: <§2.3 mutual-kNN으로 선택>          # 0..12
  pool_aud: none                                # token-level(3D ASP)
training:
  token_level: true
```

## D. 의존성 (패키지)
`torchaudio`(2.1.x), `soundfile`, `huggingface_hub`(+토큰), 데이터 추출용 `py7zr`(Clotho 7z) / `p7zip`·`zip`·`unzip`(WavCaps 분할 zip). `Stage1_audio_data_setup.md` 참조.

## D′. transitive 코드 의존 (#06 재발 방지 — pal.py 외에도 확인)
오디오 경로가 **실제 호출**하는, 세션 이전부터 수정돼 있던 파일도 동봉했다. divergence 시 #06처럼 막히므로 **버전 확인 또는 채택**:
- `src/utils/checkpoint.py` — 트레이너의 `load_alignment_layer`(3.2 앵커 로드)·`serialize_alignment_layer`(저장)에 사용. **자기기술 state_dict 포맷**이어야 함(구 pickle 포맷이면 깨짐).
- `src/models/backbones/text_models.py` — `feature_store.get_llm`→`load_llm`/`load_tokenizer`(Qwen 텍스트 추출)에 사용.
- (**동봉 안 함, 이름만 맞으면 됨** — 오디오가 호출 안 함) `src/datasets/data_utils.py`(`get_datasets`/`get_default_transforms`), `src/models/backbones/vision_models.py`(`load_lvm`): train.py/feature_store가 모듈레벨 import만 하므로 그쪽 버전이 해당 심볼을 export하면 OK.
- (**변경 없음 = 양쪽 동일**) `alignment_factory.py`, `clip_loss.py`, `siglip_loss.py`, `optim/optimizer.py`, `base_trainer.py`, `utils/utils.py`, `evaluation/retrieval.py`.

## E. Early-stop val split (양쪽 서버 동일하게)
학습 early-stop val = **WavCaps 내부 홀드아웃**(Clotho 아님 — Clotho는 평가 전용). 결정론적 레시피로 두 서버가 같은 split을 얻게 한다:

> 블랙리스트 적용 후 `as_final.json` 순서대로 남은 **92,586 클립** 리스트에 대해
> `perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))`,
> **val = perm[:2500]**, **train = perm[2500:]**.

양쪽 서버가 같은 `as_final.json` + 같은 블랙리스트(test_ac + ub8k_esc50_vggsound)를 쓰면 리스트 순서가 동일 → split 동일. (`WavCapsDataset`에 `split`/`val_size`/`seed` 인자는 아직 미구현 — 포팅 시 위 레시피로 추가하거나, 원 서버에서 추가 후 가져갈 것.)

## F. 검증 기대값
BEATs 496 tok/768-d/12층 · WavCaps 블랙리스트 후 92,586 · Clotho eval 5,225행/1,045클립. (`Stage1_audio_data_setup.md` §5)
