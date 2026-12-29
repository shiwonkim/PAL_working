# Stage 0 사양서: 토큰 anchor 구축 + 텍스트 round-trip

작성일: 2026-11-12
목적: 서버의 구현 세션이 이 문서만 보고 코드를 작성할 수 있게 한다. 결정의 근거는 `Design_decisions.md`(C6–C10, D11–D14, D23)에 있고 여기서는 "무엇을 어떻게"만 적는다.
전제: LLM = Qwen2.5-0.5B (24층, D=896, tied embedding, 기본 토크나이저는 BOS를 붙이지 않음). 텍스트는 ReLATE의 COCO 정렬 실험과 같이 캡션 원문을 그대로 넣는다 (템플릿 없음). 학습은 없다. 전부 forward.

---

## 0. 한 문장 요약

held-out 캡션의 layer L hidden state H를 고정 anchor A로 relative 좌표 R = ψ(H, A)로 바꿨다가 Ĥ = ψ⁻¹(R, A)로 되돌려 layer L 자리에 꽂았을 때, LLM의 이후 동작(마지막 층 state, 생성, PPL)이 원본 H를 꽂았을 때와 얼마나 같은지를 잰다. 깨끗한 R과 잡음 섞인 R 둘 다에서.

---

## 1. 용어와 인덱스 규약

- **layer L state**: HF `output_hidden_states=True`의 `hidden_states[L]`. 이 튜플에서 `hidden_states[0]`은 임베딩 출력, `hidden_states[l]` (1 ≤ l ≤ 23)은 **layer l−1의 출력 = layer l의 입력**, `hidden_states[24]`는 final RMSNorm을 지난 값이다. 마지막 인덱스는 norm이 적용되어 있으므로 L=24는 쓰지 않는다. 본 문서의 L은 항상 이 튜플 인덱스이고, 교체는 **`model.model.layers[L]`의 입력**(forward pre-hook)에서 한다.
- **D** = 896, **K** = anchor 수, **T** = 캡션 토큰 수.
- **A ∈ R^{K×D}**: anchor 행렬 (실제 state 공간의 값, 정규화·centering 전).
- **μ ∈ R^D, Σ ∈ R^{D×D}**: anchor 풀(§2.1 수집 후 §2.2 제외 후)의 토큰 state 평균과 공분산. **anchor와 z에 같은 μ, Σ를 쓴다.** 샘플 레벨 실험의 μ, Σ와는 별개로 토큰 풀에서 새로 추정한다.
- **ψ**: similarity. R = ψ(H, A) ∈ R^{T×K}. §3.
- **ψ⁻¹**: 역변환. §4.

---

## 2. 토큰 anchor 구축

### 2.1 풀 수집
1. 코퍼스: COCO train 캡션에서 랜덤 **20,000개** (seed 고정). 평가 캡션(§5.1)과 ReLATE val 캡션은 제외. 캡션 id 목록을 저장한다.
2. 각 캡션을 단독으로 forward (padding 없이 배치하려면 right-padding + attention mask, pad 위치 state는 버림). `hidden_states[L]`을 L ∈ {6, 12, 18} 세 층 모두 저장 (한 번의 forward로 세 층을 동시에 얻는다).
3. 저장 단위: (caption_id, position, token_id, state[896]) fp16. 20K 캡션 × 평균 ~11토큰 ≈ 22만 행 × 3층. 층당 약 400 MB.

### 2.2 제외 (C7)
- 각 캡션의 **position 0** (Qwen은 BOS가 없어 첫 토큰이 attention sink 역할, norm이 비정상적으로 큼).
- EOS, pad.
- 남은 state 중 L2 norm 상위 **0.5%** (잔여 sink/outlier). 제외된 수와 어떤 토큰이었는지 로그.

### 2.3 통계
- μ = 풀 평균, Σ = 풀 공분산 (fp32로 계산, 22만 × 896이면 메모리 문제 없음).
- shrinkage: Σ_s = (1−ε)Σ + ε·(tr Σ / D)·I, ε = 0.01 기본. 고유값 분해 Σ_s = U Λ Uᵀ, **W = Σ_s^{−1/2} = U Λ^{−1/2} Uᵀ** (ZCA). W⁻¹ = U Λ^{1/2} Uᵀ도 저장.
- 로그: Σ의 고유값 스펙트럼(상위 10개, 중앙값, 최소), effective rank = exp(entropy of normalized eigenvalues).

### 2.4 빈도 균형 (C6 g)
- token_id별 행 수가 **200**을 넘으면 랜덤 200개만 남긴다. 균형 전후의 고유 token_id 수와 총 행 수를 로그.
- 비교군으로 "균형 없음"도 만들 수 있게 플래그로.

### 2.5 anchor 생성 방식 (모두 같은 풀에서, 플래그로 선택)
| 이름 | 방법 | K |
|---|---|---|
| `kmeans` (C6 a) ✅ 기본 | ψ에 맞는 공간에서 k-means. cosine 계열: (centering/whitening 후) 단위 정규화 → spherical k-means → centroid 재정규화 후 **원 공간으로 되돌려** A 저장. WIP: whitened 공간에서 일반 k-means → centroid를 W⁻¹로 되돌리고 μ를 더해 A 저장 | {896, 1792, 3584} |
| `random_token` (C6 b) | 풀에서 랜덤 K행 | 위와 같음 + 512 |
| `token_mean` (C6 h) | token_id별 평균 (균형 후). K = 고유 token_id 수 (자동, 수천) | 자동 |
| `caption_last` (C6 d) | 캡션 마지막 토큰 state K개 (현재 샘플 레벨 실험과 동일) | 512, 3584 |
| `caption_mean` (C6 d′) | 캡션 토큰 평균 K개 | 512, 3584 |

k-means는 faiss.Kmeans(gpu) 또는 sklearn MiniBatchKMeans, niter 20, seed 고정. **A는 항상 "실제 state 공간" 값으로 저장**하고, ψ별 전처리는 로드 후 적용한다 (같은 A를 여러 ψ에서 재사용 가능).

### 2.6 anchor 파일
`anchors/{llm}_L{L}_{method}_K{K}_seed{s}.pt` 에 dict:
```
A            : float32 [K, 896]   # 원 공간
mu, Sigma_s  : float32 [896], [896, 896]
W, W_inv     : float32 [896, 896]
method, K, L, seed, eps, corpus_caption_ids, balance_cap
members      : list[K] of list[(caption_id, position, token_id)]   # kmeans/token_mean일 때 cluster 구성원 (해석용, 상위 50개만)
anchor_names : list[K] of str   # token_mean이면 토큰 문자열, kmeans면 구성원 최빈 토큰 상위 3개
```

### 2.7 anchor 진단 (학습 없이, 표 1)
각 anchor 파일과 ψ 조합에 대해:
- **조건수와 effective rank**: ψ-전처리된 anchor 행렬 Ã(§3)의 특잇값으로. pinv rcond 기본 1e-6.
- **coverage**: held-out 캡션(§5.1) 토큰 state의 ψ 기준 최근접 anchor 유사도 분포 (평균, 10/50/90 분위).
- **r 분별력**: held-out 토큰들의 r 사이 pairwise cosine 평균과 std. (샘플 anchor 실험에서 r_t가 다 비슷했던 현상의 정량화. 값이 1에 가까우면 실패.)
- **token-id retrieval**: held-out 토큰의 r로 풀 토큰 r 중 최근접을 찾아 token_id 일치율 (top-1, top-5). 절대 공간 cosine으로 같은 것을 한 상한선.

---

## 3. ψ 정의 (R = ψ(H, A), 행 단위)

전처리된 anchor 행렬을 Ã, 전처리된 state를 z̃로 쓴다. `norm(x) = x/‖x‖₂`.

| ψ | z̃ | Ã 행 | r_k |
|---|---|---|---|
| `raw_cos` | norm(z) | norm(a_k) | ⟨z̃, ã_k⟩ |
| `cen_cos` | norm(z−μ) | norm(a_k−μ) | ⟨z̃, ã_k⟩ |
| `w_cos` | norm(W(z−μ)) | norm(W(a_k−μ)) | ⟨z̃, ã_k⟩ |
| `wip` ✅ | W(z−μ) | W(a_k−μ) | ⟨z̃, ã_k⟩ = (a_k−μ)ᵀΣ_s⁻¹(z−μ) |
| `cen_ip` (선택) | z−μ | a_k−μ | ⟨z̃, ã_k⟩ |

`raw_ip`는 돌리지 않는다 (μ 성분이 지배, 레퍼런스 없음).

---

## 4. 역변환 ψ⁻¹ (Ĥ = ψ⁻¹(R, A))

### 4.1 pinv (D13 기본)
Ã⁺ = pinv(Ã) ∈ R^{D×K} (fp32, torch.linalg.pinv, rcond 1e-6; K ≥ D 권장).
- `wip`: z̃̂ = Ã⁺ r → **ẑ = μ + W⁻¹ z̃̂**. 정확 (K ≥ D, full rank).
- `cen_ip`: z̃̂ = Ã⁺ r → ẑ = μ + z̃̂. 정확.
- cosine 계열: d = Ã⁺ r는 방향만. d̂ = norm(d). norm 복원 (D14) 세 가지를 모두 돌린다:
  - `oracle`: 원래 ‖z̃‖ (상한. 텍스트 round-trip에서만 가능)
  - `mean`: 풀의 평균 norm
  - `none`: d̂ 그대로 (norm 1)
  그 뒤 되감기: `raw_cos` ẑ = n·d̂, `cen_cos` ẑ = μ + n·d̂, `w_cos` ẑ = μ + W⁻¹(n·d̂).

### 4.2 convex combination (D13 대안, 같은 표에)
w = softmax(r / τ) ∈ R^K, ẑ = Σ_k w_k a_k (A 원 공간 값으로). τ ∈ {0.01, 0.05, 0.1} 스윕. cosine 계열에서만 의미 있음 (r이 [−1,1]). μ나 W 되감기 불필요.

---

## 5. round-trip 실험

### 5.1 평가 캡션
COCO val 캡션 **1,000개** (anchor 풀과 image_id 단위로 겹치지 않게). 각 캡션에 대해 같은 image_id의 다른 캡션 1개를 "paraphrase"로 함께 저장 (§5.4 용).

### 5.2 기준 경로 (ref)
캡션 토큰을 그대로 forward. 기록:
- H_L = hidden_states[L] (교체 대상), H_last = hidden_states[23] (마지막 층 입력, norm 전)
- continuation: greedy 20 토큰
- teacher-forcing: 캡션 뒤에 고정 접미 텍스트를 붙여 PPL. 접미는 **같은 image_id의 paraphrase 캡션**을 쓴다 (예: `"{caption} In other words, {paraphrase}"`). PPL은 paraphrase 부분 토큰에서만.

### 5.3 교체 경로 (rt, 전체 T 토큰)
1. 같은 입력으로 forward하되 `model.model.layers[L]`에 forward pre-hook을 걸어, 캡션 토큰 위치(position ≥ 1; position 0은 교체하지 않음, sink 보존)의 입력 state를 Ĥ로 바꾼다.
2. Ĥ는 ref에서 저장한 H_L로부터 §3→§4로 계산 (오프라인). hook은 미리 계산된 텐서를 꽂기만 한다.
3. **생성 시 주의**: `generate()`는 prefill 1회 + decode 여러 회로 hook을 반복 호출한다. hook은 `input.shape[1] == prompt_len`인 prefill 호출에서만 교체하고 decode 호출(`shape[1] == 1`)에서는 아무것도 하지 않는다. KV cache에 교체된 값이 들어가므로 decode는 자동으로 교체된 문맥을 본다.
4. 기록: Ĥ_L, Ĥ_last, continuation, PPL.

### 5.4 잡음 round-trip (rt-noise) — Stage 2 proxy
깨끗한 R로는 선형 ψ가 거의 완벽히 복원되어 ψ 간 차이가 안 보인다. 차이는 R에 오차가 있을 때 나므로 두 가지로 오차를 만든다.
- `gauss`: R' = R + σ·std(R)·ε, σ ∈ {0.1, 0.3, 1.0}. 토큰별 독립.
- `paraphrase`: 같은 image_id의 다른 캡션으로 만든 R_para를 ASP/mean pooling해 얻은 r̄_para를 §5.5 방식으로 꽂는다. Stage 2에서 r_img가 r_t를 근사할 때의 오차와 가장 닮았다 (CapDec의 노이즈 추정 방식).

### 5.5 pooled 1토큰 round-trip (rt-pool) — Stage 2의 직접 proxy
1. R (T×K) → pooling → r̄ (K). pooling ∈ {`asp` (ReLATE 코드 그대로, 학습된 가중치가 없으면 τ_p=0.05 기본), `mean`}.
2. ĥ = ψ⁻¹(r̄) (D차원 1개).
3. 입력 시퀀스: `"<img> Describe the image:"` 꼴. 실제로는 `<img>` 자리를 임의 토큰(예: `" "`) 하나로 두고 그 position의 layer L 입력을 ĥ로 교체. position 0 sink를 피하기 위해 앞에 더미 토큰 1개를 둔다 (예: `"\n"`), 즉 교체 position = 1.
4. 비교 기준 세 개: (i) 원 캡션 T토큰을 같은 자리에 텍스트로 넣고 생성, (ii) 교체 없이 `"<더미> Describe the image:"`만으로 생성 (무조건 생성), (iii) 원 H_L을 mean pooling한 벡터 1개(역변환 없이)를 꽂고 생성 → "pooling 손실"과 "역변환 손실"을 분리.
5. 지표: 생성문과 원 캡션의 명사 회수율 (spaCy 명사 집합 교집합 / 원 캡션 명사 수), BERTScore 또는 CIDEr(ref = 같은 이미지 5캡션), 그리고 teacher-forcing PPL (ĥ 뒤에 원 캡션을 붙여 캡션 토큰 PPL).

### 5.6 지표 정리
| 지표 | rt | rt-noise | rt-pool |
|---|---|---|---|
| cos(Ĥ_L, H_L), rel-L2 (토큰 평균) | ✅ | ✅ | — |
| cos(Ĥ_last, H_last) | ✅ | ✅ | — |
| continuation exact-match / BLEU-4 vs ref | ✅ | ✅ | — |
| ΔPPL = PPL_rt − PPL_ref (paraphrase 접미) | ✅ 주 지표 | ✅ 주 지표 | — |
| 명사 회수율, CIDEr, 캡션 PPL | — | — | ✅ |

### 5.7 성공 기준 (잠정)
- rt, `wip`, K=1792, L=12: 토큰 cos > 0.99, ΔPPL < 2% → 역변환 성립.
- rt-noise `paraphrase`: ΔPPL이 "paraphrase 캡션을 텍스트로 그대로 넣었을 때의 ΔPPL"과 같은 자릿수면 합격 (잡음이 증폭되지 않음).
- rt-pool: 명사 회수율이 기준 (ii) 무조건 생성보다 유의하게 높고 기준 (iii) pooling-only에 근접하면 합격. (iii)이 이미 낮으면 문제는 역변환이 아니라 1토큰 pooling이며, Stage 2 설계(E16 토큰 수)로 넘긴다.

---

## 6. 스윕 계획 (one-factor, 기본값 고정 후 한 축씩)

기본값: L=12, K=1792, method=`kmeans`, ψ=`wip`, inverse=`pinv`, balance=200, ε=0.01.

| 순서 | 축 | 값 | 목적 |
|---|---|---|---|
| S1 | 표 1 진단만 (§2.7) | 모든 method × ψ | 학습·생성 없이 anchor 품질 비교. **여기서 샘플 anchor의 r 분별력 실패를 수치로 확인** |
| S2 | ψ | raw_cos, cen_cos, w_cos, wip (+cen_ip) | rt + rt-noise. "centering/whitening이 어디서 중요한가" |
| S3 | K | 896, 1792, 3584 (+512 random_token) | K ≥ D 필요성, 과잉 K의 영향 |
| S4 | L | 6, 12, 18 | 층별 역변환 난이도 |
| S5 | method | kmeans / random_token / token_mean / caption_last / caption_mean | anchor 선택 방법 |
| S6 | inverse | pinv / convex(τ) ; norm {oracle, mean, none} | D13, D14 |
| S7 | rt-pool | pooling {asp, mean} × 기본값 | Stage 2 proxy |
| S8 | (C10 분기) | ReLATE both-learn 체크포인트의 학습된 텍스트 anchor를 A로 | 학습 anchor의 역변환 안전성 |

S1은 반나절, S2~S4는 생성 포함 각 1~2시간 규모(1,000캡션 × greedy 20토큰). 결과는 `results/stage0/*.jsonl`에 설정 dict + 지표 dict 한 줄씩, 집계 스크립트로 markdown 표 생성.

---

## 7. 구현 메모

- **dtype**: forward는 bf16 가능하나 state 저장, μ/Σ/W/pinv는 fp32. pinv는 CPU fp64로 한 번 계산해 캐시해도 됨.
- **hook 위치 확인**: 교체 없이 hook만 건 채 H_L을 그대로 꽂아 ref와 출력이 bit-exact(또는 bf16 오차 내)인지 먼저 확인한다. 이게 안 맞으면 인덱스 규약(§1)이 틀린 것.
- **position 0**: 교체·anchor 풀·통계 모두에서 제외. 교체 시에도 원본 유지.
- **attention mask / padding**: 배치 forward 시 right padding. pad 위치 state는 어디에도 쓰지 않는다.
- **ASP**: ReLATE 코드의 pooling 함수를 그대로 import. 학습된 파라미터가 있으면 both-learn 체크포인트 것, 없으면 기본 τ_p.
- **재현성**: seed, 캡션 id 목록, anchor 파일 해시를 결과 jsonl에 기록.
- **메모리**: 20K 캡션 3층 state ≈ 1.2 GB fp16. 디스크 저장 후 memmap.
- **시간 절약**: S1(진단)은 생성이 없으므로 모든 조합을 먼저 돌려 S2 이후 조합을 추린다.

---

## 8. 산출물
1. `anchors/*.pt` (§2.6) — 이후 Stage 1에서 그대로 fixed text anchor로 사용.
2. 표 1: anchor 진단 (method × ψ × K): 조건수, eff. rank, coverage, r 분별력, token retrieval.
3. 표 2: round-trip (ψ × inverse × norm): cos_L, cos_last, BLEU, ΔPPL — 깨끗한 R과 잡음 R 각각.
4. 표 3: pooled 1토큰: 기준 (i)(ii)(iii) 대비 명사 회수율, CIDEr, 캡션 PPL.
5. 정성 샘플 20개: ref / rt / rt-pool 생성문 나란히.

이 결과로 L, K, ψ, method, inverse를 고정하고 `Design_decisions.md`의 해당 항목을 ✅로 갱신한다.
