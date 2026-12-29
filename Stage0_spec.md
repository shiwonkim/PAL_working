# Stage 0 사양서: 토큰 anchor 구축 + 텍스트 round-trip (첫 PoC)

작성일: 2026-11-12
목적: 서버의 구현 세션이 이 문서만 보고 코드를 작성할 수 있게 한다. 결정의 근거는 `Design_decisions.md`(C6–C10, D11–D14, D23). 더 넓은 설계(잡음 round-trip, convex 역변환, L·ε 스윕 등)는 `Stage0_spec_full.md`에 있고 이번 PoC에서는 하지 않는다.
전제: LLM = Qwen2.5-0.5B (24층, D=896, tied embedding, 토크나이저가 BOS를 붙이지 않음). 텍스트는 ReLATE의 COCO 정렬 실험과 같이 캡션 원문을 그대로 넣는다. 학습은 없다. 전부 forward.

---

## 0. 질문 하나

held-out 캡션의 layer L hidden state H를 고정 anchor A로 relative 좌표 R = ψ(H, A)로 바꿨다가 Ĥ = ψ⁻¹(R, A)로 되돌려 layer L 자리에 꽂았을 때, LLM의 이후 동작이 원본 H를 꽂았을 때와 얼마나 같은가. 전체 토큰을 되돌렸을 때와, 1토큰으로 pooling해서 되돌렸을 때.

---

## 1. 규약

- **L**: ReLATE의 Qwen 정렬 층. 서버에서 확인해 고정. anchor 층 = 교체 층 = 정렬 층.
- **layer L state**: HF `output_hidden_states=True`의 `hidden_states[L]`. `hidden_states[0]`은 임베딩 출력, `hidden_states[l]` (1 ≤ l ≤ 23)은 **layer l−1의 출력 = layer l의 입력**, `hidden_states[24]`는 final RMSNorm을 지난 값(사용 금지). ReLATE 코드가 쓰는 "층 L"이 이 인덱스와 같은지 먼저 확인한다. 교체는 **`model.model.layers[L]`의 forward pre-hook**(입력)에서 한다.
- **D** = 896, **K** = anchor 수, **T** = 캡션 토큰 수.
- **A ∈ R^{K×D}**: anchor 행렬. 항상 원 state 공간 값으로 저장. ψ별 전처리는 로드 후.
- **μ, Σ**: anchor 풀(§2.1 수집, §2.2 제외 후)의 토큰 state 평균·공분산. **anchor와 z에 같은 μ, Σ.** 샘플 레벨 실험에 쓰던 통계와는 별개로 토큰 풀에서 새로 추정.

---

## 2. 토큰 anchor 구축

### 2.1 풀 수집
1. 코퍼스: **COCO Karpathy train** 캡션에서 랜덤 20,000개 (seed 고정, 캡션 id 저장). Karpathy test·Flickr30k와 이미지가 겹치지 않음.
2. 캡션 단독 forward, `hidden_states[L]` 저장. 배치 시 right padding + attention mask, pad 위치 state는 버림.
3. 저장: (caption_id, position, token_id, state[896]) fp16. 약 22만 행, 400 MB.

### 2.2 제외 (C7)
- 각 캡션 **position 0** (BOS가 없어 첫 토큰이 attention sink, norm 비정상).
- EOS, pad.
- 남은 state 중 L2 norm 상위 0.5%. 제외 수와 토큰을 로그.

### 2.3 통계
- μ, Σ를 fp32로. Σ_s = (1−ε)Σ + ε·(tr Σ / D)·I, ε = 0.01.
- Σ_s = U Λ Uᵀ, **W = Σ_s^{−1/2} = U Λ^{−1/2} Uᵀ** (ZCA), W⁻¹ = U Λ^{1/2} Uᵀ. 둘 다 저장.
- 로그: Σ 고유값(상위 10, 중앙값, 최소), effective rank.

### 2.4 빈도 균형 (C6 g)
token_id별 행 수 상한 **200** (초과 시 랜덤 200). 전후의 고유 token_id 수와 총 행 수 로그.

### 2.5 anchor 방식 (같은 풀에서, 플래그)
| 이름 | 방법 | K |
|---|---|---|
| `kmeans` (C6 a) ✅ | ψ에 맞는 공간에서 k-means. cosine 계열: 전처리 후 단위 정규화 → spherical k-means → centroid를 원 공간으로 되돌려 저장. `wip`: whitened 공간에서 일반 k-means → W⁻¹로 되돌리고 μ 더해 저장. faiss 또는 MiniBatchKMeans, niter 20, seed 고정 | {896, 1792, 3584} = {D, 2D, 4D} |
| `random_token` (C6 b) | 풀에서 랜덤 K행 | {512, 896, 1792, 3584} |
| `token_mean` (C6 h) | 균형 후 token_id별 평균. K = 고유 token_id 수(자동) | 자동 |
| `caption_last` (C6 d) | 캡션 마지막 토큰 state K개 (현재 샘플 레벨 실험과 동일) | {512, 1792} |

K ≥ D가 pinv 정확 복원의 조건. 512는 K < D 비교군.

### 2.6 anchor 저장
파일 형식과 경로는 ReLATE 코드의 기존 관례를 따른다. 내용만 요구한다: A(원 공간, fp32), μ, Σ_s, W, W⁻¹, 생성 설정(method, K, L, seed, ε, balance_cap, 코퍼스 캡션 id), 해석용 메타(kmeans/token_mean이면 anchor별 구성원 (caption_id, position, token_id) 상위 50개와 anchor 이름: token_mean은 토큰 문자열, kmeans는 구성원 최빈 토큰 상위 3개). Stage 1에서 fixed text anchor로 그대로 로드할 수 있어야 한다.

### 2.7 anchor 진단 (표 1, 생성 없음)
각 (method, K) × ψ 4종:
- 전처리된 anchor 행렬 Ã의 **조건수**, **effective rank** (특잇값 엔트로피).
- **coverage**: 평가 캡션 토큰 state의 ψ 기준 최근접 anchor 유사도 (평균, 10/50/90 분위).
- **r 분별력**: 평가 캡션 토큰들의 r 사이 pairwise cosine 평균·std. 1에 가까우면 실패 (현재 샘플 anchor 실험의 "r_t가 다 비슷함"의 정량화).
- **token-id retrieval**: 평가 토큰의 r로 풀 토큰 r 중 최근접을 찾아 token_id 일치율 top-1/top-5. 절대 공간 cosine으로 같은 것을 상한선으로.

---

## 3. ψ (R = ψ(H, A), 행 단위; `norm(x) = x/‖x‖₂`)

| ψ | z̃ | ã_k | r_k |
|---|---|---|---|
| `raw_cos` | norm(z) | norm(a_k) | ⟨z̃, ã_k⟩ |
| `cen_cos` | norm(z−μ) | norm(a_k−μ) | ⟨z̃, ã_k⟩ |
| `w_cos` | norm(W(z−μ)) | norm(W(a_k−μ)) | ⟨z̃, ã_k⟩ |
| `wip` ✅ | W(z−μ) | W(a_k−μ) | ⟨z̃, ã_k⟩ |

`raw_ip`, `cen_ip`는 하지 않는다.

---

## 4. 역변환 (pinv만)

Ã⁺ = pinv(Ã) ∈ R^{D×K}, fp32(또는 CPU fp64 후 캐시), rcond 1e-6.
- `wip`: z̃̂ = Ã⁺ r → **ẑ = μ + W⁻¹ z̃̂**. K ≥ D, full rank면 정확.
- cosine 계열: d = Ã⁺ r는 방향만. d̂ = norm(d). norm 복원 (D14) 두 가지:
  - `oracle`: 원래 ‖z̃‖ (텍스트 round-trip에서만 가능한 상한)
  - `mean`: 풀 평균 norm
  되감기: `raw_cos` ẑ = n·d̂ / `cen_cos` ẑ = μ + n·d̂ / `w_cos` ẑ = μ + W⁻¹(n·d̂).

---

## 5. round-trip 실험

### 5.1 평가 캡션
- **COCO Karpathy test** (5,000 이미지) 와 **Flickr30k test** (1,000 이미지).
- 생성 포함 전체(30K 캡션)가 수십 분을 넘으면 각 셋에서 **이미지 1,000개를 샘플링**하고 이미지당 캡션 1개(첫 번째)를 평가 캡션으로, 같은 이미지의 다른 캡션 1개를 paraphrase로 사용 (seed 고정, id 저장).
- Flickr는 anchor 코퍼스(COCO) 밖 텍스트라 "코퍼스 밖 round-trip"을 같이 답한다.

### 5.2 기준 경로 (ref)
캡션 토큰을 그대로 forward. 기록:
- H_L = hidden_states[L], H_last = hidden_states[23] (norm 전)
- continuation: greedy 20 토큰
- teacher-forcing PPL: `"{caption} In other words, {paraphrase}"`에서 paraphrase 토큰만의 PPL.

### 5.3 전체 토큰 교체 (rt)
1. 같은 입력으로 forward하되 `layers[L]` pre-hook에서 position ≥ 1의 입력 state를 Ĥ로 교체 (position 0은 원본 유지).
2. Ĥ는 ref의 H_L로부터 §3→§4로 오프라인 계산. hook은 꽂기만.
3. **generate() 주의**: prefill 1회 + decode 여러 회로 hook이 반복 호출됨. `input.shape[1] == prompt_len`인 prefill에서만 교체, decode(`shape[1] == 1`)는 통과. KV cache가 교체값을 보존.
4. 기록: Ĥ_L, Ĥ_last, continuation, PPL.
5. 조합: ψ 4종 × norm {oracle, mean} (wip는 norm 불필요) × method {kmeans, random_token, token_mean, caption_last}, K=1792 (token_mean은 자동 K). 다른 K는 표 1 결과가 요구할 때만.

### 5.4 pooled 1토큰 교체 (rt-pool) — Stage 2 proxy
1. R (T×K) → pooling → r̄ (K). pooling ∈ {`asp` (ReLATE 코드 import, 학습 파라미터 없으면 τ_p = 0.05), `mean`}.
2. ĥ = ψ⁻¹(r̄) (D차원 1개).
3. 입력: `"\n<slot> Describe the image:"`. `<slot>`은 임의 토큰 1개(예: 공백)로 두고 그 position(=1)의 layer L 입력을 ĥ로 교체. position 0은 더미 `"\n"`.
4. 기준 세 개:
   (i) 원 캡션 T토큰을 같은 자리에 텍스트로 넣고 생성
   (ii) 교체 없이 `"\n Describe the image:"`만으로 생성 (무조건 생성)
   (iii) 원 H_L을 같은 pooling으로 1개로 줄여 **역변환 없이** 꽂고 생성 → pooling 손실과 역변환 손실 분리
5. 조합: pooling 2 × ψ 4종 × method 4, K=1792.

### 5.5 지표 (전부 기록)
| 지표 | rt | rt-pool |
|---|---|---|
| cos(Ĥ_L, H_L), rel-L2 (토큰 평균) | ✅ | — |
| cos(Ĥ_last, H_last) | ✅ | — |
| continuation exact-match, BLEU-4 vs ref | ✅ | — |
| ΔPPL = PPL_rt − PPL_ref (paraphrase 접미) | ✅ | — |
| 명사 회수율 (spaCy 명사 집합: 생성문 ∩ 원 캡션 / 원 캡션) | — | ✅ |
| CIDEr (ref = 같은 이미지 캡션 전부), BERTScore | — | ✅ |
| 캡션 PPL (ĥ 뒤에 원 캡션을 붙여 캡션 토큰 PPL) | — | ✅ |

### 5.6 읽는 법 (잠정)
- rt에서 `wip`가 cos_L ≈ 1, ΔPPL ≈ 0이면 역변환 자체는 성립. cosine 계열의 `oracle` vs `mean` 차이가 norm 복원의 대가.
- rt-pool에서 (iii)가 이미 (ii)에 가깝다면 문제는 역변환이 아니라 1토큰 pooling → Stage 2의 토큰 수(E16)로 넘김. (iii)는 괜찮은데 ψ⁻¹ 결과만 나쁘면 역변환 문제.
- 표 1의 r 분별력이 caption_last에서만 1에 가깝게 나오면 현재 서버 실험 실패의 원인이 확인된 것.

---

## 6. 실행 순서

1. §1 인덱스 확인: hook으로 H_L을 **그대로** 꽂았을 때 ref와 출력이 일치하는지 (bf16 오차 내). 안 맞으면 인덱스 규약이 틀린 것.
2. §2 anchor 구축 (한 번). 방식 4 × K.
3. §2.7 표 1 (생성 없음, 빠름).
4. §5.3 rt, §5.4 rt-pool. 두 평가셋.
5. 집계: 실행마다 설정과 지표를 한 레코드로 남기고(형식은 기존 관례) markdown 표 3개 + 정성 샘플 20개 (ref / rt / rt-pool 생성문 나란히)로 모은다.

## 7. 구현 메모
- forward는 bf16 가능. state 저장, μ/Σ/W/pinv는 fp32.
- position 0은 풀·통계·교체 모두에서 제외/보존.
- pad 위치 state는 어디에도 쓰지 않음.
- ASP는 ReLATE 코드의 pooling 함수를 import. both-learn 체크포인트의 학습 파라미터가 있으면 그것, 없으면 기본 τ_p.
- 결과 레코드에 seed, 평가 캡션 id 목록, 사용한 anchor 파일을 식별할 수 있는 정보를 남긴다.

## 8. 산출물
1. anchor 파일 (방식 4 × K) — Stage 1의 fixed text anchor로 그대로 사용.
2. 표 1 anchor 진단, 표 2 rt, 표 3 rt-pool (각각 COCO / Flickr).
3. 정성 샘플 20개.
이 결과로 K, ψ, method, norm 복원을 고정하고 `Design_decisions.md` 해당 항목을 ✅로 갱신.
