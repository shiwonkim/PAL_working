# Stage 0 결과: 토큰 anchor 역변환(round-trip) PoC

작성: 2026-11 (세션 자동 생성) · 코드: `src/stage0/` · 설정: Qwen2.5-0.5B (24층, D=896, BOS 없음) × DINOv2 ViT-L, COCO 캡션, **forward-only / 학습 없음**.
스펙: `Stage0_spec.md` · 결정근거: `Design_decisions.md`.

> **한 줄 요약** — 역변환(ψ⁻¹)은 성립한다. 실패 지점은 역변환이 아니라 **(1) 1토큰 압축**과 **(2) 주입층 선택**이며, 특히 **정렬이 가장 잘 되는 층(23)이 pooled 토큰 주입에는 최악**이라는 구조적 트레이드오프를 찾았다.

---

## 0. 규약 확정 (§1, §6.1)

- **층 인덱스**: HF `hidden_states[L]` = `model.model.layers[L]`의 입력 = layer L−1의 출력. 교체는 `layers[L]` forward pre-hook에서 position ≥ 1 (position 0 = attention sink 보존).
- **정렬층 매핑 검증**: ReLATE 캐시 `none_layer-23` = `hidden_states[23]` (코사인 **0.99973**, left-pad). 즉 ReLATE "layer 23" = `hidden_states[23]`.
- **항등 gate (§6.1)**: H_L을 그대로 꽂으면 logit 코사인 **1.000000** (bit-exact), 틀린 층(L+1)은 0.988~0.996 → 메커니즘·인덱스 검증 통과.

---

## 1. 정렬층 = 후반층 (mutual-kNN 전수)

저장된 레이어선택 지표 `df_alignment_5000_mutual_knnrice_True.csv` (600 pair) 내림차순:

| rank | img | txt | mutual-kNN |
|---:|---:|---:|---:|
| 1 | 22 | 23 | 0.0937 |
| **2** | **23** | **23** | **0.0930** (채택 핀) |
| 3 | 21 | 23 | 0.0866 |
| 4 | 22 | 22 | 0.0849 |

텍스트층별 최고점: **txt=23 (0.094) ≫ txt=22 (0.085) > txt=24 (0.082) > txt=21 (0.059) ─ 절벽 ─ 중간층 ~0.040**. 정렬은 **후반(21~24)에 집중**.

---

## 2. 역변환은 성립한다 — full-token round-trip (§5.3)

캡션 T토큰을 제자리에 두고 각 토큰의 L층 state를 ψ→pinv 복원본으로 교체 → continuation·ΔPPL 측정 (30쌍, K=1792).

| ψ | **L=12** exact% / BLEU / ΔPPL | **L=23 (정렬층)** exact% / BLEU / ΔPPL |
|---|---|---|
| **wip** | 96.2 / .956 / −0.13 | **100.0 / 1.000 / −0.00** |
| w_cos / oracle | 96.8 / .961 / −0.13 | 100.0 / 1.000 / −0.00 |
| w_cos / mean | 59.7 / .597 / −0.94 | 74.2 / .763 / −0.81 |
| raw_cos / oracle | 82.7 / .833 / −0.05 | 93.7 / .941 / −0.005 |

- **역변환이 생성을 구동함** — wip은 continuation을 96~100% 재현, ΔPPL≈0.
- **정렬층(23)에서 더 완벽** (100%): 주입 후 층이 1개뿐이라 복원오차가 증폭되지 않음.
- **wip 역전**: wip는 정렬 val-loss에선 꼴찌였지만 역변환에선 최강 — 정확 + norm 복원 불필요 + 수치 안정. cosine 계열은 norm을 추정해야(oracle은 cheat, mean은 손실 큼) 하고, raw는 비등방 pinv라 cos=1.0이어도 생성이 갈림.

> **"정렬 랭킹 ≠ 역변환 랭킹"** — 두 기둥(정렬 / 역변환)이 서로 다른 ψ를 선호.

---

## 3. 1토큰 압축은 안 된다 → 토큰 예산 문제 (§5.4, E16)

### 3a. rt-pool (1토큰, L=12, 30캡션)
| 구성 | caption-PPL | content-recall% |
|---|---:|---:|
| (i) full-text (캡션 텍스트 그대로) | — | **68.4** |
| (ii) uncond (무주입) | 153 | 2.2 |
| (iii) pool-only (실제 mean-pool, ψ 없음) | 239 | 1.7 |
| wip / asp | 160 | 2.6 |
| w_cos / asp | 211 | 4.0 |

1개 pooled 벡터는 base LLM에 **아무 정보도 전달 못 함** (recall ~2% vs full-text 68%; 실제 mean-pool조차 무주입보다 나쁨). spec §5.6 판정: **(iii)≈(ii) → 병목은 역변환이 아니라 1토큰 pooling.**

### 3b. N-token sweep (chunk-pooling, wip, L=12)
| N | asp PPL | mean PPL |
|---:|---:|---:|
| 1 | 173 | 269 |
| 4 | 81 | 171 |
| 8 | **51** | 57 |
| 16 | 43 | 43 |

**토큰을 늘리면 PPL 4배↓** (168→43). 1토큰이 lossy했던 것뿐 — **~8토큰 + CAP(asp) pooling이면 대부분 회복.** asp ≫ mean (적은 N에서), 즉 **CAP이 few-token 압축의 지렛대** (PAL의 CAP > mean 재확인).

---

## 4. 앵커 진단 (표1, §2.7) — 두 직교 축

method × ψ, 생성 없음. 풀 전처리: pos0 + norm상위0.5% 제외, token_id당 200 cap.

**L=12 (random_token):**
| ψ | cond | eff-rank | r-discrim | tokRetr@1 |
|---|---:|---:|---:|---:|
| raw_cos | 441 | 490 | **+0.958** | 70 |
| cen_cos | 153 | 529 | +0.056 | 70 |
| w_cos | 12 | 823 | +0.006 | 67 |
| wip | 7 | 822 | +0.005 | 65 |

- **축1 — ψ가 r-분별력 지배**: raw_cos는 r-discrim **+0.96~0.998** (모든 방식에서, 토큰 r이 거의 동일 = "r_t가 다 비슷함"의 정체) → whitening이 유일한 해결(+0.005). **정렬층(L=23)에선 raw +0.996으로 더 극단** (후반층이 더 비등방), 그래도 whitening 구제.
- **축2 — 방식이 앵커 품질 지배 (caption_last 최악):**

| 방식 (w_cos, L=12) | cond | eff-rank | coverage | tokRetr@1 |
|---|---:|---:|---:|---:|
| random/kmeans/token_mean | 7~18 | ~800 | 0.32~0.38 | 62~70% |
| **caption_last** | **237** | **639** | **0.18** | **36%** |

**caption_last(샘플/문장 앵커)는 저-rank 부분공간에 몰리고, 조건수 ~20배, 토큰정체 회복 37%** (L=23도 동일 패턴). kmeans ≈ random ≈ token_mean (K=1792면 random도 충분).

> **교차 결론**: caption_last는 **정렬에선 승자**(val-loss 5.37 < token 6.32)지만 **역변환엔 최악** → "alignment ≠ inversion"이 **앵커 수준에서도** 성립. 두 기둥이 다른 앵커를 원함.

---

## 5. ⚡ 핵심 발견: 주입층 ≠ 정렬층 (L-sweep)

N=8 asp wip 고정, caption-PPL vs 주입층 L, 옆에 정렬(mutual-kNN):

```
 L    N8-PPL   mutual-kNN      (uncond PPL = 152)
 6     22.9      0.042    │█████████████████  주입 best
 9     21.0      0.040    │██████████████████ 주입 best
12     50.7      0.037    │███████████
15     72.8      0.045    │███████
18    114.1      0.038    │███
21    156.8      0.059    │ (uncond 수준)
23    278.0      0.094    │ 정렬 best / 주입 worst
        ↑주입↑              ↑정렬↑
```

- **주입 성능은 초중반(6~9)에서 최고** (PPL 21, uncond 대비 7배↓), L 커질수록 **단조 악화** → 23에서 278 (무주입보다 나쁨).
- **정렬은 후반(23)에서 최고** (0.094), 초중반은 평평한 ~0.04.
- **깔끔한 anti-correlation**: 정렬 피크 층이 주입 최악, 주입 피크 층이 정렬 최약.

**원인**: 정렬층(23)은 마지막 블록이라 **주입된 pooled 요약을 통합·전파할 층이 없음** → 교란만. 중간층은 뒤에 층이 남아 전파됨. (full-token은 state가 제자리라 L=23에서도 100% — pooled일 때만 실패.)

---

## 6. Stage 2 설계 함의

**"anchor층 = 교체층 = 정렬층"(spec §1) 가정이 pooled stitching에서 깨진다.** Design C9의 "정렬 선택층은 주입에 부적합"을 정량 확인 (eP-ALM 뒤쪽 vs LatentLens 중간층 긴장).

| 전략 | 정렬 | 주입 | 비고 |
|---|---|---|---|
| 초중반 주입 (L~9) | 약함(0.04) | 최고(PPL 21) | 생성 우선 |
| 후반 정렬 (L=23) | 최고(0.094) | pooled 실패 | **full-token 필요** |
| 중간 타협 (L~12) | 0.037 (피크 40%) | PPL 51 (3배↓) | 둘 다 "쓸만" |
| 층×토큰 상호작용 | — | — | 후반층=full토큰 / 중간층=few(8)토큰 |

→ Stage 2는 **주입층·토큰수·정렬층을 분리해서 설계**해야 하며, 세 축의 trade-off를 위 곡선이 규정한다.

---

## 7. 한계 (정직하게)

- **Dev 규모**: 풀 2,000캡션(~21K토큰), 평가 25~30캡션. spec의 20K풀·Karpathy test/Flickr 아님.
- **base Qwen (instruction-tuned 아님, 정렬 학습 0)**: 생성/recall이 degenerate → **PPL이 깨끗한 신호**, recall은 참고.
- **텍스트 round-trip = best case**: 이미지 유래 벡터 + 생성 학습(Stage 1/3)은 별도. 이 결과는 "역변환이 아니라 압축·주입층·학습이 관건"임을 **국소화**한 것이지 방법 전체의 판정이 아님.
- **K=1792 ≥ D=896** (정확 pinv 조건). K<D(512)에선 역변환 열화 (특히 whitened).

---

## 8. 코드 맵 (`src/stage0/`, uncommitted)

| 파일 | 역할 |
|---|---|
| `model_io.py` | Qwen CausalLM 로드(eager attn) + `LayerLInjector`(슬라이스 교체, prefill-only) |
| `psi.py` | ψ 4종(raw/cen/w_cos, wip) encode + pinv decode(oracle/mean/none) |
| `anchors.py` | 토큰풀 수집(pos0/norm/빈도균형) + ZCA stats + 방식(random/caption_last/token_mean) |
| `verify_identity.py` | §6.1 항등 gate |
| `generate_eval.py` | §5.2/5.3 full-token rt (continuation·ΔPPL) |
| `rt_pool_eval.py` | §5.4 1토큰 rt-pool (+ 기준 i/ii/iii) |
| `rt_ntoken_eval.py` | N-token sweep (E16) |
| `table1.py` | §2.7 앵커 진단 (cond·rank·coverage·r-discrim·retrieval) |
| `rt_lsweep.py` | 주입층 sweep (정렬 vs 주입 trade-off) |

실행: `CUDA_VISIBLE_DEVICES=0 STAGE0_L=23 python -m src.stage0.<name>` (L은 env `STAGE0_L`, 기본 12).
