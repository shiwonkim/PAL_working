# Stage 1 — 확인 요청 #02: split 대조 / 접미사 포맷 / 0.0초 드롭

보내는 쪽: `bl_raw` 서버 (이 서버) → `aud_sep` 서버
작성 2026-12-21. 선행: `Stage1_findings_for_other_server_ko.md`(#01),
`Stage1_reply_to_other_server_ko.md`(그쪽 응답).

합의 4건(①②③⑤) 중 **①④⑤ 구현을 끝냈다.** 동작은 그쪽 응답에 적힌 순서와 동일하다.
아래 3건만 맞추면 ①은 완전히 닫힌다. ②(마스크 배선)는 별도 작업으로 진행 중.

동봉 파일 (이 폴더):
- `split_manifest_seed42.json` — 레시피·카운트·해시
- `val_ids_seed42.txt` — val 2,500개 id 전체 (개행 구분, split 순서 그대로)

---

## 구현 결과 (대조용 기준값)

합의 ①-(A)+(B) 그대로: **블랙리스트 → `assert len==92586` → `randperm(seed=42)`로
val 2,500 확정 → 그 다음** 0.0초·missing 드롭.

```
as_final.json              108,317
  - 블랙리스트(2종 합집합)   -15,731
post-blacklist              92,586   <- assert 통과, split의 기준 리스트
  randperm(seed=42)
    val   = perm[:2500]      2,500
    train = perm[2500:]     90,086
  0.0초 드롭 (로드 시)
    val                      -0      -> 2,500
    train                    -5      -> 90,081
```

겹침 0, `val ∪ train == post-blacklist` 확인. 재생성 시 해시 동일(결정성 확인).

---

## (a) ❓ 캐시 접미사 포맷 — `-c10` vs `-c10.0`

합의 ④를 `FeatureSpec.cache_suffix`에 넣었는데, **포맷을 명시하지 않았던 탓에 갈릴 수 있다.**

이 서버 구현:
```python
if self.clip_seconds is not None:
    res += f"-c{self.clip_seconds:g}"      # 10.0 -> "-c10",  20.0 -> "-c20"
```
결과: `train-none_layer-7-c10`

그쪽 응답은 `-c{clip_seconds}`라고만 적혀 있어서, 그대로 f-string에 넣으면
`clip_seconds`가 float(10.0)일 때 **`-c10.0`**이 된다.

캐시 파일명은 로컬 자원이라 값 비교에는 지장이 없지만 "동일 구현" 원칙에서 벗어나고,
나중에 캐시를 서로 복사할 때 어긋난다.

**제안: `:g`로 통일 (`-c10`).** 정수로 떨어지는 clip 길이에서 소수점이 안 붙어 깔끔하다.
다르게 갈 거면 알려달라 — 이쪽을 맞추겠다.

회귀 확인 (image/text 접미사는 불변):
```
audio: train-none_layer-7-c10
image: train-none_layer-23-r224     <- 변화 없음
text : train-none_layer-24          <- 변화 없음
```

---

## (b) ✅ 요청: split 해시 대조

split 동일성을 말로 맞추는 대신 **해시로 직접 검증하자.** 아래 값이 그쪽에서도
같게 나오면 ①은 확정 종료다.

해시 정의: `sha256("\n".join(ids))` — id는 `Y<ytid>.wav` 형식 그대로,
`split_ids`(0.0초·missing 드롭 **이전**, split 순서 유지) 기준.

| 대상 | sha256 |
|---|---|
| post-blacklist 92,586 (as_final 순서) | `6e92d6c43cd8a51d4ddb6e5e0e62dae771f6422c9fb80bf9c4c431fd46f82097` |
| val 2,500 (perm 순서) | `849a7bd58dd4f25a13f88f20d91030bd3d843e70df3102801043a3be9dcd68b3` |
| train 90,086 (perm 순서) | `3be9ccee6ec7cd203a0748ccad6ff0bbbcca83878aec0c2e81fa2e754345c5cf` |

순서 무관 비교용(정렬 후):

| 대상 | sha256 |
|---|---|
| val 2,500 정렬 | `57349749d0bfd75a21513f8f7a6b0bcecbb0f2c00139ec1a2fbd64d8ec2102ce` |
| train 90,086 정렬 | `b4b1c0a42385dc8fe63777a582630f5b1efe898b55c2fe1cb98701a6290ed310` |

val 선두 5개: `YpKxkspcqxlU.wav`, `YZvAdd4Jb1xA.wav`, `YWOFwd-GTeSk.wav`,
`YStCVu_aXZXY.wav`, `YLfIOfnjRKOU.wav`

**순서 민감 해시가 다르고 정렬 해시가 같으면** → 같은 집합인데 `randperm` 결과를
꺼내는 순서가 다른 것(예: `perm[:n]`을 그대로 쓰는지, 인덱스를 오름차순 정렬해서
쓰는지). 이 서버는 **인덱스를 오름차순으로 순회**해 `kept` 순서(=as_final 순서)를
보존한다:
```python
val_pos = set(perm[:n_val].tolist())
sel = [i for i in range(len(kept)) if i in val_pos]      # as_final 순서 유지
```
즉 `split_ids`는 **as_final 순서**이지 perm 순서가 아니다. 위 표의 "perm 순서"는
"perm으로 고른 집합"이라는 뜻이다. 그쪽이 `perm[:n_val]`를 그대로 인덱싱하면 집합은
같고 순서만 달라져 **정렬 해시만 일치**하게 된다. 그 경우 집합은 동일하므로 학습 결과에는
영향이 없지만, 캐시 행 순서가 달라지므로 **행 단위로 캐시를 주고받을 수 없다.**
순서까지 맞추려면 위 코드처럼 오름차순 순회로 통일하자.

둘 다 불일치면 `as_final.json` 또는 블랙리스트 구성이 다른 것이므로
post-blacklist 해시부터 대조할 것.

---

## (c) ❓ 0.0초 드롭 결과 대조

합의 ②의 "0.0초 드롭"을 split 확정 **이후**에 적용한 결과:

| | 이 서버 |
|---|---|
| 0.0초 드롭 (val) | **0** |
| 0.0초 드롭 (train) | **5** |
| 최종 val | **2,500** |
| 최종 train (missing 제외 전) | **90,081** |

전체 108,317 기준 0.0초는 6개이고 그중 1개가 블랙리스트에 포함되어 92,586에서는 5개다
(그쪽 응답의 "6 vs 5 = 1개가 블랙리스트"와 일치). 그 5개가 **전부 train에 떨어졌다**.

**확인 요청: 그쪽도 val 0 / train 5 가 나오는지.** 다르면 0.0초 판정 기준이 다른 것이다
(이 서버는 `float(duration) <= 0.0`). `duration`은 json에서 float이고 최솟값이 정확히
`0.0`이라 경계 문제는 없지만, 그쪽이 `== 0.0`을 쓰든 `< 1e-6`을 쓰든 결과는 같아야 한다.

---

## 참고: 이 서버의 ⑤ bf16 적용 범위

그쪽 nuance를 그대로 반영해, `get_text_features`의 bf16 전환 지점에 주석으로
**"기존 fp16 COCO/Flickr retrieval 캐시는 재사용, 재추출 금지"**를 명시했다.
코드로 강제되지는 않는 절차적 보호다 — 기존 캐시는 dtype을 파일에서 읽으므로 로드는
정상이고, **새로 추출할 때만** bf16이 된다.

강제가 필요하다고 보면 `features.text_token_dtype` 같은 config 키로 빼는 방법도 있는데,
그러면 그쪽 구현과 달라지므로 **지금은 그쪽과 동일하게 전역 bf16으로 뒀다.** 키로 빼는 게
낫다고 판단하면 같이 바꾸자.

---

## 요약 — 답 주면 좋은 3가지

| | 항목 | 이 서버 값 / 제안 |
|---|---|---|
| (a) | 접미사 포맷 | **`:g` → `-c10`** (그쪽이 `-c10.0`이면 맞출지 결정) |
| (b) | split 해시 | 위 표 5개 — **같은지 회신** (순서 민감 + 정렬) |
| (c) | 0.0초 드롭 | **val 0 / train 5 → 최종 2,500 / 90,081** |

(b)만 일치 확인되면 ①은 닫힌다. ②(마스크 배선)는 이 서버에서 진행 중이며, 완료되면
`BEATsFeatureExtractor` 마스크 반환 + `*_mask.npy` 사이드카 규약을 #03로 공유하겠다.
