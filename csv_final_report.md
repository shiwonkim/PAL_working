# CSV 파일 간 전수 교차 검토 — 2026-10-21

현재 `sources/results_csv/final/` 아래 13개 CSV의 유효 결과 2,074행과 숫자 필드 7,271개를 읽기 전용으로 검토했다. 병리 및 anchor overlap은 원본이 없어 범위에서 제외했다. 원본 CSV와 논문 파일은 수정하지 않았다.

단위는 모두 percentage point로 통일했다. 시드 42/44/123, mean/std, macro/micro, retrieval 방향, grounding val/test를 구분했다. CSV가 서로 다른 소수점 자리로 내보내진 경우 마지막 자리의 반올림 오차를 허용했다. 반올림으로 설명되는 차이는 아래 불일치 개수에서 제외했다.

## 1. 우선 확인: 기본 ViT-L + RoBERTa의 11개 데이터셋별 값

Fig. 6 상세 CSV의 `vitl_roberta` 결과 중 아래 11개 값은 main Table 1/2 CSV의 **어느 시드와도 일치하지 않는다**. 이 비교는 main mean과 single run을 비교한 것이 아니라 시드별 원래 값 3개와 비교한 것이다.

값이 다른 실험 설정에서 나왔다면 공존할 수 있으므로, CSV만으로 어느 쪽이 정답인지 단정하지 않는다. 단, 같은 설정의 동일한 체크포인트 결과로 취급하기에는 현재 근거가 부족하다.

| 방법 | 태스크·데이터셋 | Main seed42 | Main seed44 | Main seed123 | Encoder CSV | 가장 가까운 시드와 차이 |
|---|---|---:|---:|---:|---:|---:|
| ReLATE | seg / VOC20 | 32.0600 | 34.8300 | 32.7500 | 32.2660 | 0.2060 |
| ReLATE | seg / Context | 25.4300 | 24.0300 | 24.6800 | 25.5020 | 0.0720 |
| ReLATE | gr / Flickr30k | 69.0500 | 69.2800 | 68.8800 | 71.2900 | 2.0100 |
| ReLATE | gr / ReferItGame test | 50.5000 | 50.0300 | 50.8800 | 51.7400 | 0.8600 |
| ReLATE | gr / RefCOCOg test | 56.6000 | 57.9000 | 58.1500 | 57.4500 | 0.4500 |
| FreezeAlign | seg / VOC20 | 20.1500 | 19.6200 | 19.6300 | 20.0720 | 0.0780 |
| FreezeAlign | seg / Context | 22.5500 | 22.0300 | 21.6400 | 22.4470 | 0.1030 |
| FreezeAlign | seg / ADE20K | 11.9600 | 12.4200 | 11.9300 | 11.9930 | 0.0330 |
| SAIL | seg / ADE20K | 10.6700 | 10.5900 | 11.1800 | 10.7420 | 0.0720 |
| STRUCTURE | seg / ADE20K | 3.7900 | 3.8300 | 3.7300 | 3.8160 | 0.0140 |
| ASIF | seg / ADE20K | 6.3900 | — | — | 6.4310 | 0.0410 |

특히 ReLATE grounding은 Flickr30k뿐 아니라 ReferItGame과 RefCOCOg도 해당한다. Segmentation은 ReLATE VOC20/Context, FreezeAlign 3개 데이터셋, SAIL/STRUCTURE/ASIF의 ADE20K가 해당한다. 차이가 작은 segmentation 건도 어느 시드와도 맞지 않으므로 별도 추적 대상으로 남겼다.

파일 위치: main은 `table1_zs_retrieval.csv`, `table2_seg_grounding.csv`; encoder는 `appendix/from_figure6_encoder_diversity_per_dataset.csv`. 모든 행 번호는 `encoder_main_comparisons.csv`에 기록했다.

## 2. 시드 출처가 태스크에 따라 다르게 보임

- 같은 기본 encoder pair의 **classification·retrieval**: 모든 방법의 값이 main **seed42**와 반올림 범위에서 맞는다.
- **Grounding의 STRUCTURE·SAIL·FreezeAlign**: 모두 main **seed123**과 맞는다.
- Grounding ReLATE는 어느 시드와도 맞지 않는다.
- CSA/ASIF는 main에서 단일 결과만 있어 seed 일치 판정의 의미가 trainable method와 다르다.

이는 숫자에서 추론한 일치 패턴이다. encoder CSV에는 seed/checkpoint 식별자가 없어 실제 seed를 확정할 수 없다. 단일 시드 실험이라는 설명만으로는 부족하므로 export에 task별 seed와 checkpoint ID를 추가하는 것이 필요하다. 임의로 ReLATE를 seed123 값으로 덮어쓰지 않았다.

## 3. Encoder summary와 dataset-wise detail 사이 28건

`figure6_encoder_diversity.csv`의 task 평균과 `appendix/from_figure6_encoder_diversity_per_dataset.csv`를 task별로 평균 낸 값이, 반올림을 고려해도 28개 평균에서 다르다. 가장 큰 차이는 0.0700pp다.

| Encoder pair | 방법 | Task | 요약 CSV | 상세에서 계산 | 차이(요약−상세) |
|---|---|---|---:|---:|---:|
| vitl_roberta | ASIF | seg | 12.500000 | 12.513000 | -0.013000 |
| vitl_roberta | STRUCTURE | seg | 7.930000 | 7.941000 | -0.011000 |
| vitl_roberta | SAIL | seg | 18.010000 | 18.029000 | -0.019000 |
| vitl_roberta | FreezeAlign | seg | 18.140000 | 18.170667 | -0.030667 |
| vitl_qwen25 | ASIF | seg | 9.530000 | 9.542667 | -0.012667 |
| vitl_qwen25 | STRUCTURE | seg | 6.200000 | 6.209000 | -0.009000 |
| vitl_qwen25 | SAIL | seg | 14.790000 | 14.808667 | -0.018667 |
| vitl_qwen25 | FreezeAlign | seg | 9.640000 | 9.651667 | -0.011667 |
| vitl_qwen25 | ReLATE | seg | 22.210000 | 22.235000 | -0.025000 |
| vitl_gteqwen2 | ASIF | ret | 15.070000 | 15.085000 | -0.015000 |
| vitl_gteqwen2 | STRUCTURE | seg | 9.330000 | 9.339667 | -0.009667 |
| vitl_gteqwen2 | SAIL | seg | 17.410000 | 17.430000 | -0.020000 |
| vitl_gteqwen2 | FreezeAlign | ret | 44.100000 | 44.042500 | +0.057500 |
| vitl_gteqwen2 | FreezeAlign | seg | 16.840000 | 16.869667 | -0.029667 |
| vitl_gteqwen2 | ReLATE | cls | 53.000000 | 52.944000 | +0.056000 |
| vitl_gteqwen2 | ReLATE | seg | 27.110000 | 27.143667 | -0.033667 |
| vitl_mpnet | ASIF | seg | 11.800000 | 11.814000 | -0.014000 |
| vitl_mpnet | STRUCTURE | seg | 7.270000 | 7.282000 | -0.012000 |
| vitl_mpnet | SAIL | seg | 17.700000 | 17.721000 | -0.021000 |
| vitl_mpnet | FreezeAlign | seg | 16.790000 | 16.809667 | -0.019667 |
| vitl_mpnet | ReLATE | seg | 23.780000 | 23.813000 | -0.033000 |
| vitb_roberta | ASIF | seg | 20.530000 | 20.549667 | -0.019667 |
| vitb_roberta | STRUCTURE | seg | 20.330000 | 20.361667 | -0.031667 |
| vitb_roberta | SAIL | ret | 39.300000 | 39.230000 | +0.070000 |
| vitb_roberta | SAIL | seg | 18.240000 | 18.263000 | -0.023000 |
| vitb_roberta | FreezeAlign | seg | 18.560000 | 18.580667 | -0.020667 |
| vitb_roberta | ReLATE | seg | 24.190000 | 24.221333 | -0.031333 |
| vitb_mpnet | ASIF | seg | 19.290000 | 19.315000 | -0.025000 |

현재 Fig. 6과 supplementary의 encoder 표는 상세 CSV를 사용하므로 위 요약/상세 차이가 그대로 논문 내 이중 소스 불일치로 이어지지는 않는다. 그러나 1번의 main/encoder 상세 불일치는 해결되지 않은 상태다.

## 4. Scaling 요약과 상세 사이 15건

`figure5_datascale.csv`의 시드별 task 평균과 `appendix/from_figure5_datascale_per_dataset.csv`에서 같은 시드의 데이터셋 평균을 구한 값이 다른 15건이다. 모두 ASIF이며 최대 0.0300pp다.

| 방법 | Size | Task | Seed | 요약 CSV | 상세에서 계산 | 차이(요약−상세) |
|---|---|---|---|---:|---:|---:|
| ASIF | 1000 | seg | seed44 | 6.640000 | 6.647333 | -0.007333 |
| ASIF | 2000 | seg | seed42 | 8.050000 | 8.055667 | -0.005667 |
| ASIF | 2000 | seg | seed123 | 7.310000 | 7.321667 | -0.011667 |
| ASIF | 5000 | seg | seed42 | 10.000000 | 10.010000 | -0.010000 |
| ASIF | 5000 | seg | seed44 | 9.100000 | 9.106667 | -0.006667 |
| ASIF | 10000 | seg | seed42 | 10.730000 | 10.743667 | -0.013667 |
| ASIF | 10000 | seg | seed44 | 10.550000 | 10.556333 | -0.006333 |
| ASIF | 10000 | seg | seed123 | 10.470000 | 10.483667 | -0.013667 |
| ASIF | 20000 | cls | seed42 | 40.980000 | 40.968000 | +0.012000 |
| ASIF | 20000 | seg | seed42 | 11.410000 | 11.421333 | -0.011333 |
| ASIF | 20000 | seg | seed44 | 11.150000 | 11.163000 | -0.013000 |
| ASIF | 20000 | seg | seed123 | 11.540000 | 11.549000 | -0.009000 |
| ASIF | 50000 | seg | seed42 | 12.000000 | 12.011667 | -0.011667 |
| ASIF | 50000 | seg | seed44 | 11.980000 | 11.994333 | -0.014333 |
| ASIF | 50000 | seg | seed123 | 12.650000 | 12.665667 | -0.015667 |

## 5. Standard deviation 계산 규칙 혼재: 404개 필드

3-seed의 mean/std를 다시 계산했다. 반올림 범위를 허용하면 mean 자체의 산술 오류는 없었다. 다만 sample std(ddof=1)와는 맞지 않고 population std(ddof=0)와 맞는 std가 404개 있다.

- `figure5_datascale.csv`: 77개
- `appendix/from_figure5_datascale_per_dataset.csv`: 327개

나머지 890개의 3-seed std는 sample std와 호환된다. 두 정의 모두와 호환될 정도로 값이 작은 경우도 이 890개에 포함되어 있으므로, 890개 전부의 계산 구현을 sample이라고 확정하는 것은 아니다. sample/population 중 어느 쪽과도 맞지 않는 std는 최종 반올림 허용 기준에서 없었다.

예: CSA 1K classification seed값 0.0678, 0.0821, 0.0719의 저장 std는 0.0060이다. population std는 약 0.006012이고, sample std는 약 0.007364다. 논문에서 sample std를 쓰므로 CSV의 std를 직접 사용하면 uncertainty가 작게 나올 수 있다. 현재 scaling 그림은 seed에서 sample std를 재계산하여 이 문제를 피하고 있다.

개별 404개 필드는 `internal_stat_issues.csv`에 파일·행 번호, 저장값, sample/population 재계산값을 기록했다.

## 6. 형식·완전성

- `figure6_encoder_diversity.csv`의 2행은 중복 header다. 실제 결과는 144행이다. 데이터 중복 key는 없었다.
- NaN/Inf/음수/백분율 단위 범위 오류, 두 개만 있는 불완전한 seed 행은 발견하지 못했다.
- CSA 110K는 task 4개 summary가 없다. 이전에 알고 있던 placeholder이며 신규 수치 불일치와 구분한다.
- Scaling summary 중 11개 task행은 대응 dataset-wise detail이 부족하다. CSA full segmentation 1개, ASIF 500의 cls/ret/seg 3개, ASIF full의 cls/ret/seg 3개, ASIF 110K의 4개다. 상세 부재이므로 잘못된 값이라고 단정하지 않는다. full-data의 일부는 main Table 1/2로 대체 검산할 수 있고 일치했다. 500은 현재 본문에서 사용하지 않는다.

## 7. 일치한 연결 지점

다음 대조에서는 반올림 범위를 넘는 불일치가 없었다.

- Main Table 1/2 ↔ K=512의 데이터셋별 PAL 결과
- Main Table 1/2 ↔ tau=0.03의 데이터셋별 PAL 결과
- K=512 ↔ tau=0.03의 모든 공통 데이터셋별 시드 값(val 포함)
- Main ↔ 존재하는 full-data 상세 값(모든 방법)
- Main ↔ 모든 방법의 full-data task summary
- Learnable ASP ↔ K=512 ↔ tau=0.03 ↔ full PAL의 summary 값
- K sweep 및 tau sweep의 summary ↔ dataset detail
- Macro 보조 CSV의 5개 dataset 값 ↔ macro task average

`table1_zs_MACRO.csv`는 micro와 다른 지표이므로 main의 micro 결과와 직접 불일치로 집계하지 않았다.

## 8. 정정·후속 확인

이전 검토는 각 논문 표/그림이 연결된 CSV를 제대로 반영했는지에 집중했으며, 실험 간 동일 설정의 값까지 모두 같다는 검증은 부족했다. 이번 목록은 그 실험 간 비교를 추가한 결과다.

우선순위는 ① 기본 encoder pair의 ReLATE grounding 3건과 segmentation 8건의 체크포인트/평가 설정 확인, ② encoder summary 및 ASIF scaling summary를 확정한 상세 결과에서 재생성, ③ std를 sample 기준으로 통일, ④ seed/checkpoint metadata 추가다. 현재는 어느 원본이 맞는지 추정해서 덮어쓰지 않았다.
