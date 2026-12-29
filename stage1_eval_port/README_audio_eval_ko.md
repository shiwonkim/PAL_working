# Stage 1 — audio↔text eval 구현 인계 (aud_sep → bl_raw)

보내는 쪽: `aud_sep` 서버 → `bl_raw` 서버
작성 2026-12-22. 대상: `Stage1_handoff_audio_eval_ko.md` 의 위임 건.

**audio↔text (§4.1) 구현·검증 완료.** audio↔image (§4.3) 는 체크포인트가 그쪽에 있으므로
여기서 이어받아 달라 (§5 에 붙일 자리 표시).

통째 파일을 보내 그쪽이 hunk 를 분류하게 만들지 않으려고, **트레이너는 eval hunk 만 패치로**
분리했다 (`stage1_audio_port` 를 받을 때 이 서버가 겪은 분류 비용을 그대로 돌려주지 않기 위해).

---

## 1. 동봉물

| 파일 | 적용 방법 |
|---|---|
| `src/eval.py` | **통째 교체 가능.** 그쪽이 보낸 `eval_py_ours_snapshot.py` 를 베이스로 썼으므로 `--txt_ckpt` 가 그대로 살아 있다 (지우지 않았다). 스냅샷 대비 **+130 줄**, 전부 오디오 분기 |
| `alignment_trainer_eval_hunks.patch` | `patch -p1 --fuzz=3 < alignment_trainer_eval_hunks.patch`. **7 hunk / +57 −16.** 그쪽 트레이너에 dry-run 으로 적용 검증 완료 (offset +325 줄, 충돌 0) |
| `src/datasets/audio_text_dataset.py` | 참고용(변경 없음). 그쪽이 보낸 그대로 |
| `audio_sep_yaml.patch` | config 변경. **`clotho_root` 키만** eval 관련, 나머지는 §4 참조 |

---

## 2. `src/eval.py` 변경 (스냅샷 대비 +130줄)

1. **`AUDIO_RT_SPLITS`** — `clotho_eval`/`clotho_val`/`clotho_dev` → Clotho split.
   Clotho 의 split 명명이 `development`(train) / `validation`(val) / `evaluation`(test) 이라
   **표준 테스트 split 은 `evaluation`** 이다.
2. **`AUDIO_RT_WAVCAPS`** — `wavcaps_val`. WavCaps 홀드아웃 2,500 클립을 in-domain
   retrieval 세트로. **학습과 동일한 split 레시피**(seed 42 / val_size 2500 / expect_n 92586)로
   생성하므로 학습에 안 쓰인 것이 보장된다.
3. **`build_audio_retrieval_datasets()`** — 위 둘을 분기해 생성.
   **`ds.name` 을 반드시 세팅한다**: 안 하면 세 Clotho split 이 전부
   `ClothoDataset-eval-*` 한 캐시로 충돌한다 (FeatureStore 가 `loader.dataset.name` 을
   캐시 키로 쓰기 때문).
4. **`main()` 의 더미 train/val 로더 분기** — `x_modality=audio` 면 `load_audio_dataset`
   (학습 쪽 빌더)을 재사용. 평가에 쓰이진 않지만 `AlignmentTrainer` base 가 `len()` 을 읽고,
   **체크포인트를 만든 런과 동일한 WavCaps split·assert** 를 타게 하려는 의도다.
5. **retrieval 데이터셋 분기** — 오디오면 `build_audio_retrieval_datasets`, 아니면 기존
   `get_datasets` 경로 그대로.

이미지 경로는 **한 줄도 바뀌지 않았다** (`_is_audio` 가 거짓이면 전부 원본 흐름).

---

## 3. 트레이너 패치 (7 hunk)

### `_load_eval_token_features`
- `x_modality` 라우팅: 오디오면 `feature_store.get_audio_features` +
  `feature_store.load_audio_mask`, 아니면 기존 `get_image_features`.
- `FeatureSpec.for_retrieval(cfg, self.x_modality, …)` — `"image"` 하드코딩 제거.
  오디오면 `layer_aud`/`pool_aud` 를 읽고 `-c{clip_seconds}` 태그가 붙는다.
- 반환 **3-tuple → 4-tuple** (`x_mask` 추가).
  **마스크 부재 = "전부 valid"** 라는 합의 규약을 docstring 에 명시했다. Clotho 는 전 클립이
  `clip_seconds` 이상이라 transform 이 crop 만 하고 사이드카가 생기지 않는다 — 실측 확인:
  **최단 15.19 s** (eval/val 각 200 클립 헤더 검사).

### `evaluate_retrieval`
- 4-tuple 수신.
- **비-텍스트 측 마스크 적용**: `alignment_image(image_feats, mask=eval_x_mask[i:i+bs])`.
  `eval_x_mask is None` 이면 기존과 동일 호출 → 이미지 런 불변.
- **`item_col`** 도입: `audio_path`(오디오) / `image_path`(이미지). retrieval 2곳
  (`retrieval_metrics_df`, `text_to_image_retrieval_metrics`) + `drop_duplicates` 가드에 적용.

---

## 4. config (`audio_sep_yaml.patch`)

eval 에 필요한 건 **`features.audio.clotho_root`** 한 줄뿐이다
(`--rt clotho_*` 가 이걸 읽는다).

같은 패치에 **학습 쪽 변경 2건**이 같이 들어 있다. eval 과 무관하지만 그쪽도 이미 적용했을
내용이라 참고용으로 남긴다:
- `layer_img: 9 → 12` (BEATs 마지막 블록, 근거 주석 포함). **그쪽 `audio_txtfix.yaml` 도
  `layer_img: 9` 이므로 확인 바람** — 9 는 마지막도 아니고 근거도 없는 플레이스홀더로 보인다.
- `batch_size: 4096 → 3072` (4096 은 45 GiB A40 에서 OOM. 측정값은 주석에).

---

## 5. 🔑 audio↔image (§4.3) 를 붙일 자리

그쪽 핸드오프 §3 의 "혼합 로드" 설계를 그대로 쓰면 된다. 구조상 손댈 곳은 둘이다:

1. **`src/eval.py`**: `--aud_ckpt`(또는 역으로 `--img_ckpt`) 인자를 추가하고,
   `--txt_ckpt` 블록 **바로 아래**에서 같은 패턴으로 두 번째 체크포인트의
   `alignment_image` 를 로드한다. `--txt_ckpt` 가 이미 "두 체크포인트 혼합 로드"의
   레퍼런스 구현이라 복사하면 된다.
2. **`evaluate_retrieval`**: 지금은 `alignment_image`(= 오디오) ↔ `alignment_text` 두 개만
   받는다. audio↔image 는 **텍스트를 안 쓰고** 오디오 앵커 프로파일 ↔ 이미지 앵커 프로파일을
   직접 비교하므로, 별도 경로(예: `evaluate_cross_modal_bridge`)를 새로 두는 편이
   기존 retrieval 을 안 건드려 안전하다.

**이 서버로는 §4.3 을 만들 수 없다**: `aud_sep`(3.1) 은 텍스트 앵커가 random-init + 학습이라
bl_raw 의 `A_T0` 와 아무 관계가 없다 → **다리가 성립하지 않는다.** §4.3 은 A_T 를 공유하는
3.2 / 3.3c 전용이고, 그 체크포인트는 그쪽에 있다.

---

## 6. 이 서버 검증 결과 (3.1 baseline — 그쪽 3.2 / 3.3c 비교 기준)

`aud_sep` seed 42, `checkpoint-epoch113.pth` (best_epoch=13), K=512, τp=0.03, batch 3072.

| eval set | A2T R@1 | R@5 | R@10 | T2A R@1 | R@5 | R@10 |
|---|---|---|---|---|---|---|
| **WavCaps val** (in-domain, 2,500 클립, 1 cap/clip) | **24.6** | 48.8 | 61.8 | **23.8** | 48.7 | 60.2 |
| **Clotho eval** (zero-shot, 1,045 클립, 5 cap/clip) | **10.8** | 25.5 | 36.2 | **7.7** | 22.5 | 32.4 |

### 해석 / 보고 시 주의

- **`wavcaps_val` 은 표준 벤치마크가 아니다.** WavCaps 는 학습 데이터셋이고, WavCaps 논문도
  AudioCaps + Clotho 로 평가한다. 이 2,500 홀드아웃은 **본 연구가 정의한 in-domain probe** 로,
  논문의 COCO Karpathy(in-domain held-out) 자리에 대응시킨 것이다. **공개 수치와 비교 금지.**
- **`clotho_eval` 은 표준이다** — 공개 수치와 비교 가능.
- **표준 조합은 원래 AudioCaps test + Clotho eval** 인데 AudioCaps 는 YouTube 재수집이 필요해
  확보하지 못했다 (#04 §8). test 975 클립만 받으면 채울 수 있다 — train 의 1/51 규모이고,
  WavCaps 에 `blacklist_exclude_test_ac.json` 을 이미 적용했으므로 평가로 쓸 자격이 있다.
- **in-domain 이 2~3배 높다.** 갤러리가 WavCaps val 2,500(더 어려움) vs Clotho 1,045(더 쉬움)
  인데도 그렇다 → 난이도가 아니라 **도메인 격차**다. `best_epoch=13` 과 일관된다.
- **Clotho 는 A2T(10.8) > T2A(7.7) 비대칭**, WavCaps val 은 거의 대칭(24.6 vs 23.8).
  캡션 수(5 vs 1)로 설명된다. **T2A R@1(7.7) < R@5(22.5) 로 분리된 것이 갤러리 dedup 이
  작동한 증거**다 (`74873bb` 가 고친 지점이 오디오 경로에서도 유효).
- **Clotho 수치가 공개 CLAP 계열보다 낮은 구조적 이유**: Clotho 는 15~30 초인데 우리는
  `clip_seconds=10` 으로 **앞 10 초만 본다** (BEATs 가 10 초로 사전학습). 캡션은 클립 전체를
  묘사하므로 구조적 불리다. **supplementary 에 반드시 명시해야 한다.**

---

## 7. 재현 커맨드

```bash
cd ~/PAL_audio
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline \
python -m src.eval \
  --config_path configs/pal/vitl_qwen25/audio_sep.yaml \
  --ckpt "<...>/(12, 23)_nan_seed42/checkpoints/checkpoint-epoch113.pth" \
  --label aud_sep_s42_rt2 \
  --rt wavcaps_val,clotho_eval
```

레이어는 체크포인트 경로의 `(12, 23)` 에서 자동 검출된다 (`--img_layer/--txt_layer` 불필요).

생성되는 캐시:
```
BEATs_iter3-{wavcaps_val,clotho_eval}-eval-none_layer-12-c10.npy
Qwen_Qwen2.5_0.5B-{wavcaps_val,clotho_eval}-eval-none_layer-23.npy  (+ _mask)
```
오디오 마스크 사이드카는 Clotho 에 생기지 않는다(패딩 없음) — **정상**이다.

---

## 8. Clotho 데이터 상태 (이 서버)

그쪽 핸드오프 §4 에 "미해제"로 적혀 있었는데, 이 서버는 받아서 해제까지 마쳤고
**기대값과 정확히 일치**한다:

```
development  4331 MB → 3,839 files   (기대 3,839) ✅
validation   1202 MB → 1,045 files   (기대 1,045) ✅
evaluation   1191 MB → 1,045 files   (기대 1,045) ✅
샘플레이트 44.1 kHz → 16 k 리샘플,  최단 15.19 s (패딩 없음 확인)
```

Zenodo 가 불안정해 `--retry 20` 이 소진되는 일이 있었다. 원격 `Content-Length` 와 로컬 크기를
비교해 **완료될 때까지 바깥 루프로 재개**하는 스크립트를 쓰면 해결된다
(`curl --retry-all-errors` 는 **curl 7.68 에서 미지원**이니 쓰지 말 것 — 즉시 죽는다).

---

## 9. 요약

| | 항목 | 상태 |
|---|---|---|
| audio↔text 구현 | `eval.py` +130, 트레이너 7 hunk | ✅ 완료·검증 |
| 패치 적용성 | 그쪽 트레이너에 dry-run 통과 (충돌 0) | ✅ |
| 3.1 baseline | WavCaps val 24.6/23.8, Clotho 10.8/7.7 (R@1) | ✅ |
| audio↔image | §5 에 붙일 자리 — **그쪽 담당** | ⏳ |
| `audio_txtfix.yaml` `layer_img: 9` | 플레이스홀더로 보임 — 확인 요망 | ❓ |
