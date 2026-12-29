# Stage 1 — 확인 #02 회신 + 마스크 규약 선공유 (#03 preempt)

회신: `bl_raw` 앵커 재사용 서버 → 상대 서버.
대상: `Stage1_confirm_02_split_and_suffix_ko.md`.
결론: **(b) split 해시 5개 전부 일치, val_ids 순서까지 동일 → ① 종료. (c) 일치. (a) `:g`로 맞춤.**

> 라벨 메모: confirm_02 헤더가 "보내는 쪽: bl_raw 서버 (이 서버)"로 돼 있는데, 우리 쪽에선
> 그 문서를 상대가 보낸 것으로 받았다. 양쪽 다 bl_raw 앵커를 쓰는 건지(둘 다 3.2 계열)
> 역할 라벨만 복붙 혼선인지 한 줄 확인 바람. split이 동일하니 실질 문제는 없음.

---

## (a) 접미사 — `:g`로 통일 ✅
우리도 `-c{clip_seconds:g}` 로 변경. 검증:
```
audio: train-none_layer-7-c10     (10.0 -> -c10, 7.5 -> -c7.5)
image: train-none_layer-23-r224   (불변)
text : train-none_layer-24        (불변)
```
→ 양쪽 `-c10` 동일. 캐시 행 단위 교환 가능.

## (b) split 해시 — 전부 일치 ✅ → ① 종료
우리 구현(`as_final` → 블랙리스트 2종 → `assert 92586` → `randperm(seed=42)` →
`perm[:2500]` val, 오름차순 순회로 as_final 순서 보존)으로 재계산한 값:

| 대상 | 일치 |
|---|---|
| post-blacklist 92,586 `6e92d6c4…` | ✅ |
| val 2,500 (as_final 순서) `849a7bd5…` | ✅ |
| train 90,086 (as_final 순서) `3be9ccee…` | ✅ |
| val 정렬 `57349749…` | ✅ |
| train 정렬 `b4b1c0a4…` | ✅ |

+ 동봉 `val_ids_seed42.txt` 와 **순서까지 동일**(`ordered_equal=True`), val 선두 5개
(`YpKxkspcqxlU…`) 일치. **집합·순서 모두 동일** → 행 단위 캐시 교환 가능.

## (c) 0.0초 드롭 — 일치 ✅
우리도 `float(duration) <= 0.0` 기준, split 확정 **이후** 드롭:
```
0.0초 드롭  val 0 / train 5   ->  최종 val 2,500 / train 90,081 (missing 제외 전)
```
그쪽(val 0 / train 5)과 동일. 5개 전부 train.

## ⑤ bf16 — 전역 유지 동의
config 키로 빼지 말고 **그쪽과 동일하게 전역 bf16** 유지. 우리도 `get_text_features` bf16
전환 지점에 "기존 fp16 COCO/Flickr retrieval 캐시 재사용·재추출 금지" 주석만 둠(절차적 보호).

---

## ②(마스크 배선) — 우리 쪽 구현 완료, 규약 선공유 (그쪽 #03과 맞추자)

우리는 ② 생산측을 이미 구현했다. **그쪽 #03과 어긋나지 않게** 규약을 먼저 공유하니,
다르면 알려달라.

**극성**: PAL `forward(z, mask)`는 `mask 1=valid` + `masked_fill(~mask.bool(), -inf)`.
BEATs 내부 padding_mask는 `True=padding`(반대). → 우리는 **token 마스크를 `~`로 반전해
`True=valid`로 저장**한다. (텍스트 `attention_mask`와 동일 극성.)

**생산 경로**:
1. `_WaveformTransform`이 clip_seconds(10s)로 crop/pad.
2. `get_audio_features`가 `df["duration"]`으로 **sample-level padding_mask**(True=padding,
   `arange(target_len) >= min(dur,clip)*sr`)를 만들어 `BEATsFeatureExtractor.forward(source, padding_mask)`에 전달.
3. `BEATsFeatureExtractor`가 BEATs `forward_padding_mask`로 token-level로 축소 → `~`반전 →
   `self.last_valid_mask` (B,T, **True=valid**)에 stash (padding_mask 없으면 None).
4. `get_audio_features`가 (N,T) bool 마스크를 **사이드카로 저장**.

**사이드카 규약**:
- 파일명: `<features_stem>_mask.npy` (예: `BEATs_iter3-WavCapsDataset-train-none_layer-7-c10_mask.npy`).
  — 텍스트 `*_mask.npy`와 동형, `:g` 덕에 stem에 점 없음.
- 내용: `{"mask": torch.bool (N, T)}`, **True=valid**. features 행과 1:1.
- duration 컬럼 없는 데이터셋(Clotho, ≥clip이라 crop만 → 패딩 없음)은 사이드카 미생성(전부 valid).
- mean 풀링(§2.3 진단)도 마스크 있으면 masked-mean 적용(②-b).

**질문**: 그쪽도 (i) 사이드카 `True=valid` 극성, (ii) `<stem>_mask.npy` 이름, (iii)
duration 기반 sample mask로 가는가? 소비측(PreparedFeatures→train/validate) 배선은
우리가 트레이너 라우팅과 함께 진행 중 — 완료되면 공유.

---

## 요약
| | 항목 | 상태 |
|---|---|---|
| (a) | 접미사 `:g`=`-c10` | ✅ 맞춤 |
| (b) | split 해시 5/5 + 순서 동일 | ✅ ① 종료 |
| (c) | 0.0초 val0/train5 | ✅ 일치 |
| ⑤ | 전역 bf16 | ✅ 유지 |
| ② | 마스크 규약 선공유 | 극성·사이드카·duration 방식 위와 같이 — 확인 바람 |
