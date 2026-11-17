# Experimental Setup 및 supplementary 작성용 자료 체크리스트

작성일: 2026-10-25

## 목적과 현재 상태

기존 `protocol_review_20261025.md`의 5절에 남겨둔 실험 자료 목록을, 추가 자료 검토와 최근 논의를 반영해 다시 정리했다. **아래 모든 내용을 새로 설명하거나 실험할 필요는 없다.** 이미 확인된 설정은 재전달하지 않아도 되며, 실제 최종 run에 사용한 config·명령·짧은 설명·관련 코드로 미확인 부분만 보충하면 된다. 모델 checkpoint나 전체 데이터는 필요하지 않다.

본문 Setup은 **Datasets and Evaluation / Baselines / Implementation Details**의 세 항목으로 구성한다. 아래의 본문·supplementary 배치는 초안 기준이며, 구체적인 실험에만 해당하는 조건은 그 실험 절에서 설명한다.

코드에서 확인된 동작과 최종 결과 run의 설정은 구분한다. Constructor/default 값만으로 실제 run의 설정을 확정하지 않는다. 최종 CSV와 run의 연결은 실행 명령 또는 run 이름을 간단히 표시하는 정도면 된다.

## 1. 이미 확보된 내용 — 재전달 불필요

- General-domain 기본 encoder identifiers: `vit_large_patch14_dinov2.lvd142m`, `sentence-transformers/all-roberta-large-v1`.
- 기본 feature layer: image `blocks.23.add_1`, text hidden state 24; image input 224.
- **Layer selection을 초기 실험에서 수행했다는 사용자 확인.** 선택 결과를 반복 실행하지 않기 위해 설정 파일에 고정한 사정은 논문에 설명하지 않는다. 선택 기준과 절차는 아래에서 추가 확인한다.
- COCO train2014: 82,783 images에서 image당 첫 caption 하나를 선택하는 main 구성.
- Frozen encoder의 feature caching 및 두 anchor matrices만 학습하는 기본 구성.
- Main ReLATE: K=512, pooling temperature 0.03, contrastive temperature 0.05; 별도 projector·structure loss·mixup·ASIF 후처리 비활성화.
- 제공 설정의 AdamW, batch size 4096, betas (0.9, 0.95), weight decay 1e-4, cosine scheduler, 최대 1000 epochs, early-stopping patience 200. 실제 run에서 다른 override가 있었다면 차이만 알려주면 된다.
- Main seed 목록: 42, 44, 123.
- Method에 필요한 pooling·loss·dense scoring·upsampling의 공통 연산.
- ReferItGame을 explicit variant/splits와 generic JSONL evaluator로 실행하는 경로.
- Grounding 본문 결과와 모든 task average는 **test split** 기준.
- Encoder diversity는 기본 encoder pair를 포함해 모두 seed 42 단일 시드로 비교.
- 본문 pathology: CRC100K는 ensemble, SICAP과 LC25000은 기본 prompt 구성의 Balanced Acc.; LC25000-Lung/Colon 및 추가 지표는 supplementary.
- ASIF는 일반 benchmark 비교에서 제외하고 ablation에서만 다룸.

## 2. 공통 학습 및 layer selection

| 추가로 필요한 정보 | 전달하기 좋은 자료 | 논문 배치 |
|---|---|---|
| **Layer selection의 실제 기준**: CKA인지 다른 기준인지, 사용 데이터·샘플 수, candidate layers, image/text pair를 고르는 규칙 | Selection 코드와 실행 명령 또는 짧은 절차 설명. Main 본문의 CKA 표현을 그대로 사실로 가정하지 않음 | 본문: 기준·선택 결과. Supplementary: 탐색 범위·세부 절차 |
| 학습/validation 데이터 구성과 checkpoint 선택 기준 | `get_datasets` 등 split 생성 코드, validation 명칭·크기, 모니터링한 loss/metric과 방향 | 본문: 데이터 구분·checkpoint 기준. Supplementary: 구체적 분할 규칙 |
| LR-finder 동작과 실제 선택된 learning rate | `base_trainer.py`의 관련 함수, 최종 run config/log의 LR. Seed별로 다르면 각각 | 본문: LR 또는 선택 방식. Supplementary: 탐색 범위·선택 규칙 |
| 최종 run에서 공통 설정을 바꾼 부분 | 최종 merged config 또는 기존 config 대비 override. 기존 명령과 동일하면 동일하다는 확인만 | 본문: 핵심 값. Supplementary: 전체 재현 설정 |
| 실제 GPU 모델/VRAM, 주요 software versions | 짧은 환경 정보 또는 environment 파일 | 본문: GPU. Supplementary: 주요 버전 |

Best epoch와 실제 소요 시간은 이미 기록되어 있다면 함께 주면 좋다. 모든 seed의 epoch를 본문에 나열할 필요는 없다. 비용 분석에 시간을 사용할 때는 feature extraction 포함 여부, 학습·평가 시간의 범위를 구분한다.

## 3. 태스크별 평가

| 항목 | 추가로 필요한 정보·자료 | 논문 배치 |
|---|---|---|
| Classification | `zero_shot_metadata.py` 등 실제 class names와 dataset별 templates; 최종 evaluation flags. 최종 CSV가 micro/macro 중 어느 key를 취했는지 연결 | 본문: 데이터셋·split·Acc. 정의·prompt 사용 방식. Supplementary: 전체 prompt/class-name 목록 |
| Retrieval | `retrieval.py`와 dataset/split loader; Flickr30k·COCO test split 출처, gallery image 수, COCO 1K/5K 및 fold averaging 여부, caption 수·multiple positives 처리 | 본문: split/gallery와 양방향 R@1. Supplementary: 세부 매칭·집계 규칙 |
| Segmentation | 최종 실행 명령/config, dataset별 split, 실제 label/class 목록과 text templates. 기존 코드에서 확인한 foreground 평균·ignore label 처리와 다른 override가 있는지 | 본문: 데이터셋·split·mIoU-fg. Supplementary: 클래스/배경/ignore 처리와 prompt 목록 |
| Phrase grounding | Flickr30k Entities split 출처; ReferItGame annotation 변환 및 split 출처; RefCOCOg split variant/출처(예: UMD/Google 중 실제 사용한 것), 각 최종 실행 명령 | 본문: test split·Pointing Acc.·hit 정의. Supplementary: annotation 준비·복수 box 처리 등 |
| 평균·표준편차 | 기존 CSV가 dataset별 score를 seed 안에서 평균한 뒤 seed 간 mean/std를 구했는지 확인. Main 3-seed 평가가 동일한 seed checkpoint를 태스크 전반에 사용하는지도 확인 | 본문: 공통 보고 규칙. 그림별 예외는 해당 caption/절 |

Main general classification은 제공 문서상 micro accuracy지만, 평가 코드 자체는 여러 지표를 계산하므로 **최종 결과에 사용한 key**로 확정한다. 관례에 맞추려 임의로 지표를 바꾸지 않는다.

## 4. Baselines와 ablation

### 필요한 자료

- CSA, STRUCTURE(MLP), SAIL, FreezeAlign의 실제 학습/evaluation configs 또는 비교 조건 요약.
- 동일 encoder·layer·학습 pair budget·평가 split을 공유하는지, 예외가 있다면 무엇인지.
- Baseline별 head 구조와 주요 하이퍼파라미터, 원 논문 권장값 사용 여부, tuning 데이터·범위. 최종 config와 차이만 전달해도 된다.
- Segmentation/grounding에서 각 baseline의 patch representation을 만드는 실제 코드 경로. 모든 방법을 일괄적으로 “MaskCLIP trick”이라 설명해도 되는지 현재 문구를 검증할 자료.
- CSA의 데이터 의존 설정과 training-free 결과의 seed/샘플링 조건.
- Ablation의 Fixed K=512 / K=82K: anchor 샘플링·seed, ASIF top-k/exponent 등 적용값과 적용 순서, pooling 설정. Fixed no-trick supplementary 결과는 해당 설정과 연결.
- MHA: STRUCTURE와 같은 MLP head, learned-query MHA의 query/head 수·차원, 학습 설정. 기존 설명에서 이미 전달한 사항은 config에 없는 값만 보충.
- Projection-head ablation: 추가 head 구조·차원과 나머지 조건 유지 여부.

### 배치

- **본문 Setup:** 실제 비교 대상, 공통 조건, STRUCTURE의 MLP variant 사용 등 해석에 필요한 선택.
- **본문 ablation 절:** 비교 축과 바뀌는 요소. ASIF 인용 및 fixed-anchor 설정 설명.
- **Supplementary:** 방법별 세부 config, tuning 범위, dense decoding, main에 싣지 않는 ablation 조건.

Related Work의 메커니즘 설명을 반복하거나 projection-free 대비를 주요 비교 조건으로 내세우지 않는다.

## 5. Pathology — 본문 specialized-domain 절 및 supplementary

- UNI/PubMedBERT의 정확한 checkpoint identifiers, feature layers, input resolution/preprocessing, 실제 학습 config.
- Pathology alignment 학습 데이터의 정확한 출처·크기, pair 선택/필터링, validation 구성, 평가 데이터와의 중복 제거 여부 및 수행한 경우 그 방법.
- CRC100K, SICAP, LC25000 및 Lung/Colon 평가 split·클래스 목록·출처. LC25000은 특히 실제 train/test 분할 방식과 사용한 공개 split이 있는지.
- CRC100K의 최종 ensemble templates/class synonyms 전체와 CONCH 제공 원본의 출처. SICAP/LC25000의 실제 기본 prompt 목록.
- General VLM·pathology VLM별 정확한 checkpoint, 권장 image resolution/preprocessing, class prompt 구성, zero-shot 평가 방식. CONCH 해상도 변경은 최종 설정으로 명시.
- Balanced Acc., weighted F1, SICAP Cohen's kappa의 계산 코드/설정. Kappa가 unweighted/linear/quadratic 중 무엇인지, F1 averaging·클래스 집계 범위 확인.

**본문 specialized-domain 절:** 학습 데이터·encoder·평가 데이터, CRC prompt ensemble의 예외, 주요 지표와 비교 조건.

**Supplementary:** 모든 prompt, split 준비, VLM별 입력 설정, 추가 데이터셋·지표 및 pathology scaling 조건.

이 정보는 공통 Experimental Setup에 모두 넣는 것이 아니라, 병리 실험을 재현할 수 있도록 함께 확보하는 자료다.

## 6. 추가 분석 및 supplementary 실험

| 실험 | 확인할 조건 | 배치 |
|---|---|---|
| K / pooling temperature sweep | 실제 탐색값, 바뀌는 변수 외 고정 조건, seed별 run과 최종 score 연결 | 본문 해당 절: 주요 조건. Supplementary: 전체 설정 |
| General-domain data scaling | 데이터 크기 목록, image/pair 단위, seed별 subset 샘플링, 작은 subset이 큰 subset에 포함되는지, caption 선택, validation·학습 schedule 유지 여부 | 본문: sampling·seed의 핵심. Supplementary: subset 생성 절차 및 110K 데이터 출처·구성 |
| Pathology scaling | 위 sampling/schedule 조건과 동일하게 확인; Full의 정확한 크기, CRC ensemble 유지 | Supplementary. 선택한 다섯 점을 사용했다는 사실과 크기 명시, 전체 구간의 단조 증가로 확대 해석하지 않음 |
| Encoder diversity | 모든 checkpoint identifiers·layers, layer selection 적용 방식, resolution, default와 다른 학습/evaluation 조건 | 본문: 조합과 단일 seed. Supplementary: 조합별 전체 설정 |
| Anchor overlap | 최근 전달한 metric 문서·CSV 외에, matched/mismatched 구성, mismatch sampling/seed, top-k와 weight 처리에 미기록 사항이 있는 경우만 | 본문: 핵심 정의. Supplementary: 세부 계산·전체 k 결과 |
| Computational cost | 측정 hardware, batch/input/token 수, 측정 반복·동기화·평균 방법, feature extraction/학습/추론 포함 범위, 파라미터 수 산정 범위 | 본문: 비교 조건과 주요 수치. Supplementary: 측정 절차 |
| Qualitative figures | 이미 받은 grounding/anchor 데이터 외에 설명되지 않은 heatmap 생성·sample 선택 조건이 있으면 보충 | 해당 절/caption 또는 supplementary. 새 이미지 재전달 불필요 |

## 7. 전달 형식과 우선순위

기존 `sources/results_csv/final/appendix/protocol/` 아래에 예를 들어 `experimental_setup_materials/`를 만들어 원 코드 경로를 보존해 넣으면 된다. 폴더 이름은 자유다.

짧은 README에 아래만 적어주면 충분하다.

1. 파일별 역할과 원래 경로.
2. 어떤 실험/최종 CSV에 해당하는지.
3. 기존 main 설정과 다른 부분.
4. 코드에 없는 split 출처·실제 LR·hardware 같은 정보.

**우선 전달하면 좋은 자료:** layer selection 절차, validation/checkpoint 기준, 실제 LR 선택 자료, prompt metadata, retrieval split/평가 helper, grounding annotation 출처, baseline 비교 설정.

병리·추가 분석 자료는 그다음 묶음으로 전달해도 된다. 기존에 확보한 자료와 중복되는 파일은 다시 복사할 필요 없다. 새로운 실험을 요구하는 목록이 아니며, 확인되지 않은 항목은 미확인이라고 표시해주면 된다.
