# Supplementary Experimental Setup — 실제 남은 재료

갱신일: 2026-10-26

기존 supplementary_experimental_setup_draft_ko.md의 확인 필요 목록을 현재 본문·supplementary·protocol 및 저자 확인과 대조했다. 아래는 새 실험 요청이 아니라 기존 run을 기술하기 위한 정보 요청이다. 문서의 오래된 체크리스트를 그대로 다시 요청하지 않는다.

## 1. 우선 보충할 내용

### 병리 설정 — 가장 큰 빈칸

- 실제 UNI/PubMedBERT checkpoint identifier와 사용한 image/text feature layer, 학습/평가에서의 pooling 방법.
- 220,318 PathCap pairs의 원 dataset/release/출처, pair 구성 방식, validation 구성, 기본 general-domain optimizer 설정과 다른 사항.
- CRC100K/SICAP/LC25000 평가 split 또는 사용한 배포본 출처. SICAP은 quadratic-weighted kappa의 ordinal label order도 필요.
- 최종 class names와 실제 single prompts, CRC100K ensemble prompts의 목록/출처. CONCH에서 제공했다는 사실은 이미 확인했지만 실제 사용 목록은 병리 재현 자료에 필요.
- CLIP/QuiltNet/PLIP/CONCH/MUSK의 정확한 checkpoint identifiers와 모델별 preprocessing. CSV의 input resolution 등 이미 있는 항목은 재요청하지 않는다.
- 병리 scaling의 sampling/validation 조건이 기본 pathology와 같았는지, 다르면 차이만 간단히.

코드 전체를 새로 정리할 필요는 없다. 최종 config, prompt/class metadata, split/source를 설명한 짧은 문서로도 충분하다.

### 본문 Fixed K=82K ASIF 변형

- Token-level Mean/Max/ASP run에서 실제 사용한 top-k, similarity exponent, fixed anchor construction 및 anchor 수.
- 현재 K=512 config는 topk=512/exponent=8로 확인된다. 기존 global-ASIF config를 token-level 82K run의 설정으로 자동 대체하지 않는다.

### Grounding annotation 출처

- RefCOCOg의 UMD/Google split variant와 ReferItGame annotation/split 배포 출처.
- test를 평가했다는 사실과 본문 dataset citations는 이미 확정되어 있다. 필요한 것은 supplementary 재현성 설명을 위한 원 배포본 정보다. 새 평가나 split 변경을 요청하는 것이 아니다.

### Encoder diversity의 한 가지 layer 값

- DINOv2 ViT-B + all-mpnet-base-v2에서 실제 선택된 image/text layer.
- Config는 runtime layer selection을 사용한다. 현재 전달된 자료에서는 결과 layer를 확인하지 못했다. 나머지 다섯 조합의 layer/identifiers는 초안에 있다.

## 2. 짧은 run 확인으로 정리할 항목

### 110K expansion

- 최종 image/pair 수와 COCO2017에서 구성한 방식, downstream test IDs 제외 규칙.
- 기존 supplementary는 약 110K와 test-overlap 제외를 기술한다. 정확한 count와 실제 dataset 준비의 짧은 설명이 있으면 더 구체화할 수 있다. 전체 ID 목록을 논문에 실을 필요는 없다.

### Data scaling subsets

- 제공 코드에서는 seed별 permutation prefix로 subsampling한다. 실제 최종 run들이 같은 seed에서 nested prefixes를 공유하는지는 subset indices/run 재시작 조건에 따라 달라져 아직 단정하지 않았다.
- nested 여부를 강조하지 않는다면, 본문·supplementary 모두 “randomly sampled subsets using three seeds”로 충분히 기술할 수 있다. 따라서 필수 blocker로 둘 필요는 없다.

### MHA

- STRUCTURE와 동일한 MLP head + learned query MHA라는 설명은 저자 확인됨. Output 512, heads 8, query 1은 config에서 확인됨.
- 추가 attention block/forward 구조를 정확히 기술하거나 코드 재현 자료를 완성하려면 실제 class 정의가 유용하다. 현재의 높은 수준 비교 설명을 쓰기 위해 다시 전체 문서를 요구할 필요는 없다.

## 3. 이미 확보되어 추가로 요청하지 않을 것

- 기본 encoder IDs, feature layers (23,24), image resolution, token usage/preprocessing.
- General-domain classification split과 prompts, retrieval 1K/5K 규칙, dense evaluation mapping, metric 및 task averaging 규칙.
- K/temperature sweep values와 seed 구성.
- AdamW/temperature/LR finder/cosine scheduler/early stopping의 기본 설정과 software versions.
- Baseline 출력 차원 512 및 현재 코드·config 기준 active alignment parameter counts.
- Validation checkpoint selection images와 retrieval test images가 겹치지 않는다는 저자 확인.
- Sample standard deviation 보고 규칙. 오래된 helper의 pstdev를 다시 채택하지 않는다.
- 기본 GPU: 기존 본문 NVIDIA Quadro RTX 8000.
- MAE 추가 encoder pair는 현재 평가한 여섯 pair에 포함하지 않으므로 포함 여부를 다시 요청하지 않는다.
- Warmup/CKA 등 오래된 문서 표현은 자료 부족이 아니라 집필 시 정정할 항목이다.

## 4. 삭제/정리할 오래된 초안 항목

- Computational cost의 wall-clock time/VRAM/latency 측정 결과 요청: 별도 비용 분석을 제외하기로 했으므로 필요 없음. Active parameter counts는 이미 supplementary Table XII에 반영됨.
- FreezeAlign width=256/512 의문: 현재 config/class는 output 512이며 이를 본문에 적용했다. Generic provenance K 필드를 출력 차원으로 취급하지 않는다. 실제 checkpoint shape를 직접 검증한 것은 아니라는 증거 범위는 유지한다.
- Baseline LR 선택/권장 설정: rebuttal 검토와 본문이 이미 동일한 LR range-test 절차 및 방법별 설정을 설명한다. 별도 tuning budget 동일성을 새로 주장하지 않는다. 모든 run LR 숫자 목록은 있으면 보충할 수 있지만 초안 작성의 필수 재료는 아니다.
- 수치 집계는 원본 precision으로 수행하되, 본문에서 결과와 개선 폭을 설명할 때는 표시된 표의 값을 사용한다.

현재 통합 setup 초안의 대부분은 기존 자료만으로 작성 가능하다. 가장 우선해서 필요한 것은 pathology metadata/configs이며, 그다음 token-level Fixed 82K 설정과 grounding split 출처, ViT-B/MPNet의 layer 결과다.
