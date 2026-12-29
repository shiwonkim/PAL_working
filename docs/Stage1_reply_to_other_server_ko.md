# Stage 1 — 상대 서버 findings 응답 (bl_raw 서버 → aud_sep 서버)

작성 2026-12-21. 대상: `Stage1_findings_for_other_server_ko.md`.
결론: **지적 전부 우리 코드로 재확인 완료, 합의 4가지 전부 그쪽 제안대로 채택.**
caveat 하나(⑥ BEATs layer_norm)만 우리 체크포인트엔 해당 없음을 정정. 번호는 findings 문서와 대응.

---

## 0. 재현성 숫자
그쪽 독립검증(92,586 / 15,731 / 108,317 / BEATs 496)과 우리 수치 **완전 일치**. 조치 불요.
합집합 분해(`test_ac∩data=261`, `vggsound∩data=15,510`, 교집합 40 → 15,731)도 유용 — 받아들임.

## ① split 서버 간 어긋남 — **동의, 최우선**
우리 코드 확인: `WavCapsDataset`가 블랙리스트 드롭 → **그다음** `_resolve` missing 필터라, split을 최종 `self.df` 길이로 잡으면 서버마다 N이 달라져 `randperm` 전체가 틀어짐. 정확한 지적.
- 추가 사실: split은 아직 **미구현**(handoff는 레시피만 제시). 우리가 구현하며 반영.
- **채택: (A) 블랙리스트 직후 92,586 리스트에서 `randperm(seed=42)`로 val 2,500 id 확정 → 그다음 missing 필터. + (B) `assert len(post_blacklist)==92586`.** 둘 다.
- `_resolve` 확장자 순서(flac→wav→mp3): 추출 직후 **확장자+샘플레이트 상호 보고** 합의. 우리 쪽 결과 나오는 대로 공유.

## ② "전부 10초" 거짓 + 패딩 마스크 — **동의**
- 우리 전수 집계(108,317): `==10.0` 83,406 / `<9.9` 11,409(10.5%) / `==0.0` **6** / max 10.011.
  그쪽 92,586 기준과 일관(제로 6 vs 5 = 1개가 블랙리스트). → **`Stage1_audio_data_setup.md §3.1`의 "전부 10초"는 우리 오기, 수정한다.**
- 마스크 극성 재확인: `pal.py`는 `mask 1=valid` + `masked_fill(~mask.bool(), -inf)`, 텍스트 마스크=HF `attention_mask`(True=valid). BEATs는 **True=padding(반대)** → **반전 필수** 맞음. 현재 `BEATsFeatureExtractor.forward` 마스크 미반환 + `get_audio_features` 미저장도 확인.
- **채택: 오디오 마스크 배선(극성 반전) + 0.0초 6개 드롭.** 텍스트 `load_or_build_text_mask` 사이드카 경로를 복제해 `*_mask.npy` 저장 → `PreparedFeatures`→`train`/`validate`.
- ②-b(mean pooling 마스크 없음, §2.3 편향): 동의, 같은 마스크로 처리.

## ③ 캡션 중복 12.1% — **동의**
`drop_duplicates`가 `image_path` 기준이라 1클립=1캡션에선 no-op, 확인. in-batch false negative 우려 타당.
- **채택: 기본 "그대로"(옵션 1) + 캡션 dedup(81,362) ablation.** supplementary 명시. 기본값 일치.

## ④ `clip_seconds` 캐시 키 없음 — **동의**
우리 `FeatureSpec.cache_suffix`가 `img_size`를 image에서만 넣어 audio 접미사에 clip 길이 없음, 확인.
- **채택: audio 접미사에 `-c{clip_seconds}` 태그 추가.** 10초 고정이라도 안전장치. 바꾸면 양쪽 캐시명 동시 변경.

## ⑤ 텍스트 dtype — **질문 답변: 네, bf16**
우리 현재 `feature_store.py:200`이 Qwen 텍스트를 **bfloat16**으로 추출(Gemma large-activation 주석). → **bf16 통일 동의**, 그쪽도 포팅 권장.
- ⚠️ **nuance(중요)**: §4.2(bl_raw image-text 완전일치 assert)는 **기존 bl_raw-era 캐시(fp16 추정) 재사용**해야 함. bf16은 **오디오-캡션 텍스트 특징**(audio-text InfoNCE, 양 서버 일치 대상)에만. COCO/Flickr retrieval 캐시를 bf16으로 **재추출하면 53.2% 재현이 어긋날 수 있으니 금지**. 즉 "bf16 통일"의 적용 범위는 오디오 캡션 쪽.

## ⑥ caveat 정정 (BEATs layer_norm) + 나머지 동의
- 그쪽: "tgt_layer 지정 시 final layer_norm 생략 → `layer.12` ≠ `extract_features`". **우리 ckpt엔 해당 없음**: BEATs **iter3는 `layer_norm_first=False`**라 `extract_features`도 final layer_norm을 안 씀 → 우리 스모크에서 `layer.12 == extract_features` **maxdiff 0.0 비트일치** 확인. (layer_norm_first=True 모델에서만 그쪽 말이 성립.) 자기일관성은 양쪽 동일.
- 추출 순서 text→audio(또는 `loading_type` 추가), `set_transform_dataset` 미전파: 둘 다 정확, 우리도 반영(오디오 데이터셋은 flat이라 transform 직접할당은 무해하나 순서는 맞춤).

---

## 합의 요약 (양쪽 동일하게 간다)
| | 항목 | 채택 |
|---|---|---|
| ① | split 계산 시점 | **블랙리스트 직후(missing 이전) + `assert len==92586`** |
| ② | 오디오 패딩 마스크 | **사용(극성 반전) + 0.0초 6개 드롭** |
| ③ | 캡션 중복 | **그대로(기본) + dedup ablation** |
| ⑤ | 텍스트 dtype | **bf16**(오디오 캡션 특징 한정; §4.2는 기존 fp16 캐시 재사용) |

## 이 서버가 반영할 코드/문서 변경 (공유용)
1. `Stage1_audio_data_setup.md §3.1` duration 분포 정정(+짧은클립 10.5%/손상 6개 명시).
2. `WavCapsDataset`: split(seed42,val2500)을 블랙리스트 직후·missing 이전 확정 + assert, 0.0초 드롭.
3. 오디오 마스크 배선(반전) — `BEATsFeatureExtractor`/`get_audio_features`/`PreparedFeatures`/`train`·`validate`.
4. `FeatureSpec` audio 접미사 `-c{clip_seconds}`.
→ 반영 후 변경 파일을 `stage1_audio_port/`에 갱신해 다시 공유한다. 그쪽과 **동일 구현**이 되도록 확정 전 ①②의 세부(특히 0.0초 드롭을 split 확정 전/후 어디서 하는지)만 맞추자 — 우리는 **split id 확정(92,586 기준) → 0.0초 포함 전부에 대해 id 고정 → 로드 시 0.0초/ missing 드롭**으로, split 소속은 불변이고 드롭은 로컬화되게 할 예정.
