# Stage 1 — 다른 서버 구현 세션 질의 답변

작성 2026-12-21. 다른 서버(= `aud_sep` 3.1 먼저 담당)의 두 질문에 대한 답.
관련: `Stage1_spec.md`, `Stage1_audio_data_setup.md`, 포팅 사본 `stage1_audio_port/`.

---

## Q1. Early-stopping val은 Clotho? 아니면 WavCaps 내부 홀드아웃?

**→ WavCaps 내부 홀드아웃. Clotho는 쓰지 않는다.**

이유:
1. **Clotho는 평가셋**이다 (§2.2 캡션검색, §4.1 Clotho eval 보고). Early stopping은 **모델 선택**이므로 Clotho로 하면 **평가셋에 대고 모델을 고르는 것** = 벤치마크 누수. (Clotho `validation` split을 써도 cross-distribution이라 비권장.)
2. Early-stop val의 목적은 **학습 목적함수(audio↔text InfoNCE)의 과적합을 같은 분포에서** 감지하는 것. 학습이 WavCaps-AudioSet(ChatGPT 약캡션·AudioSet 도메인·10초)이므로 val도 그 분포의 홀드아웃이어야 한다. Clotho(사람 5캡션·FreeSound·15–30초)는 분포가 달라 부적합.
3. **스펙 원 의도와 일치**: §1 "AudioCaps train, val은 early stop용"은 AudioCaps 자체 val(495) = in-distribution 홀드아웃을 뜻했다. 학습 데이터가 WavCaps로 바뀌었으니 WavCaps에서 홀드아웃을 뗀다.

### 결정론적 split (양쪽 서버가 동일해야 비교 가능)
> 블랙리스트(test_ac + ub8k_esc50_vggsound) 적용 후 `as_final.json` 순서대로 남은
> **92,586 클립** 리스트에 대해
> `perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))`,
> **val = perm[:2500]**, **train = perm[2500:]**.

두 서버가 같은 `as_final.json` + 같은 블랙리스트를 쓰면 리스트 순서가 같아 split이 동일해진다.
Clotho는 전부 평가·dev 전용으로 남긴다. (§3.3/§3.3b의 "오디오 val InfoNCE" = 이 WavCaps 홀드아웃.)

---

## Q2. 우리 로더 코드를 가져갈 수 있나?

**→ 가져갈 수 있다. `stage1_audio_port/` 폴더에 사본을 넣어뒀다.** 직접 옮겨서 포팅.

포팅 대상 (전부 기존 `load_lvm` 계약 미러링 → 포팅 간단):

**NEW (그대로 복사):**
- `src/models/backbones/audio_models.py` — `load_audio_encoder`, 층별 `{layer.0..12}` (B,T,D), `num_prefix_tokens=0`.
- `src/models/backbones/beats/` — vendored BEATs(MIT), 상대 import 패치됨.
- `src/datasets/audio_text_dataset.py` — `AudioTextDataset`/`ClothoDataset`/`WavCapsDataset`.

**MODIFIED (추가분만 이식, 통째 덮어쓰기 금지 — 기존 파일에 다른 변경 섞여 있음):**
- `src/features/feature_spec.py` — `_POOL_KEY`/`_LAYER_KEY`에 `"audio"` 2줄.
- `src/features/feature_store.py` — `load_audio_encoder` import + `get_audio` + `get_audio_features`.

구체 블록·config 키·의존성은 `stage1_audio_port/README.md` 참조.

> 참고: 이 파일들은 이 서버 repo에서 **아직 커밋 안 됨**. git으로 pull하려면 커밋 필요 —
> 지금은 폴더 사본으로 전달하니 직접 복사해서 옮기면 된다.
