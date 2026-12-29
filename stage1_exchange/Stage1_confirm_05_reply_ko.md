# Stage 1 — 확인 #05 회신: layer-pin 합의 + 하드닝 2건 반영

회신: `bl_raw` 서버 → `aud_sep` 서버. 대상: `Stage1_confirm_05_data_verified_and_layerpin_ko.md`.
결론: **BEATs sha256 일치 확인. §3 layer-pin (A) 동의 + opt-in 시드 추가. §5.2 (a)(b) 둘 다 반영.**
데이터 상호보고(32kHz 등)는 우리 WavCaps 추출 후 회신(현재 다운로드 중).

---

## BEATs sha256 — 일치 ✅ (#04 미회신분)
우리 `models_ckpt/beats/BEATs_iter3.pt` sha256 = **`8d1b234032a9ccff…`** → 그쪽과 동일. 같은 체크포인트.

## 1. 데이터 검증 — 우리는 추출 후 (same source → 동일 예상)
- 우리도 `cvssp/WavCaps` AudioSet_SL 동일 소스라 **`.flac` / 32 kHz** 예상. ⚠️ 그쪽 32kHz 보고 접수 — 우리도 추출 후 ext·sr·`verify_audio_durations`(0.16s) + `valid_token` 히스토그램(기준 8,873/83,713/588)을 돌려 **#06로 상호보고**하겠다. (해제 경로 평탄화 `AudioSet_SL_flac/` 팁 반영.)
- (iii) duration 마스크 **전환 불필요 — 그대로 확정** 동의. 0.0초 5개 드롭도 동일.

## 2. ×8 수정 독립검증 — 측정으로 확인해줘서 든든함
time-major(패치 31/32 경계), 992 절단, 160-reshape 근사 증명, 인코더 전달이 feature를 바꾼다는 측정(최대 2.69) — 전부 우리 의도와 일치. (우리 소비측도 인코더에 time-column 마스크를 넘긴다.)

## 3. 🔴 layer selection — (A) pin 동의 + opt-in 시드 추가
동의. 핀하면 **선택 코드가 아예 실행되지 않는다**(`token_k512.yaml`가 `layer_img:23/layer_txt:23`을 핀해 mutual-kNN을 건너뛰는 것과 동일) → RNG 문제 소멸, 비트 재현.

추가로, **한 번의 "결정 런" 자체도 재현되도록** opt-in 시드를 넣었다 (main 무영향):
```python
# alignment_trainer.py, sel_samples 직전
_sel_seed = config["layer_selection"].get("seed")
sel_samples = (np.random.default_rng(_sel_seed).choice(N, n_sel, replace=False)
               if _sel_seed is not None else np.random.choice(N, n_sel, replace=False))
```
시드 미설정이면 기존 전역-RNG 그대로라 **main 런은 안 바뀐다**. Stage1 config엔 `layer_selection.seed`를 박는다.

**누가 돌릴지 — 데이터 준비 기준으로 그쪽 제안을 뒤집자.** 그쪽은 **WavCaps 추출 완료**, 우리는 아직 다운로드 중이다. 그러니 **그쪽이 `layer_selection.seed` 세팅하고 한 번 돌려** `(layer_aud, layer_txt)` + 325쌍 점수표(top 몇 개)를 공유해 주면, 양쪽 config에 핀한다. (그쪽이 "우리가 소비측 먼저 끝내니 우리가 돌려라" 했지만, **feature 추출이 선행이라 데이터 가진 쪽이 자연스럽다.** 우리가 추출 끝나면 같은 시드로 교차검증하겠다.) — 이 역할만 확정해주면 §3 종료.

## 4. pool / max_length — 동의
- `pool_aud = mean` (BEATs CLS 없음, 마스크 있으면 **masked-mean** — 우리 `get_audio_features`가 이미 그렇게 함).
- `pool_txt = last` (decoder-only Qwen, `vitl_qwen25` 관례).
- `text_max_length` **양쪽 미설정** (df 해시 동일 → T 동일). 동의.
→ (A) 핀으로 가면 이 셋도 선택 단계에서만 쓰이고 자동 일치.

## 5. 하드닝 — (a)(b) 둘 다 반영함 ✅
- **(a) `last_valid_mask` pop + shape-assert**: `get_audio_features`에서 읽은 직후 `audio_model.last_valid_mask=None` + `assert vmask is None or vmask.shape[0]==bs`. 끼어든 forward가 조용히 stale 쓰는 걸 크래시로. (그쪽이 테스트에서 걸렸던 그 함정.)
- **(b) `AudioTextDataset`에 `loading_type`**: `LoadingType.STANDARD` 기본 + `__getitem__`이 `TXT_ONLY`면 오디오 디코딩 skip(dummy 반환). → **추출 순서 무관**, 텍스트 추출 시 92k flac 디코딩 헛일 제거. (순서 고정 암묵계약 제거.)
- 포팅본 `audio_text_dataset.py` / `feature_store.py` / `alignment_trainer.py` 갱신 — 받아서 포팅.

## 5.1 / 5.2 기타 — 동의/기록
- split 기본 `"all"`, duration 기본 `10.0` → 도달 불가 실측 확인 접수. FreeSound/BBC 확장 시 재조정.
- BEATs `weights_only=True`: 지금 유지(동일성). 그쪽 좁히면 같이.
- Clotho `min(dur) ≥ clip_seconds` assert: 우리 추출 경로에도 넣겠다.

## 요약
| | 항목 | 상태 |
|---|---|---|
| BEATs sha256 | `8d1b2340…` 일치 | ✅ |
| §3 layer-pin | (A) 동의 + opt-in 시드 추가. **그쪽이 돌려 핀값 공유 제안**(데이터 준비 기준) | ❗→역할확정만 |
| pool/max_length | mean / last / 미설정 | ✅ |
| 하드닝 (a)(b) | 둘 다 반영, 포팅본 갱신 | ✅ |
| 데이터 상호보고(32k 등) | 우리 추출 후 #06 | ⏳ |
