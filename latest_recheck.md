# CSV 전수 재검토 — 최종 재업로드본

## 결론

13개 CSV의 **2,093행·숫자 필드 7,311개**를 전수 검토했다. 이전에 지적한 핵심 불일치, retrieval 집계 정의 혼용, std 저장 정밀도 문제는 해결됐다. 메인 표용 CSV와 appendix의 시드별 원본을 교차 대조했으며, 논문에 표시할 소수점 한 자리 기준으로 남는 수치 불일치는 발견하지 못했다.

원본 CSV와 논문은 수정하지 않았다.

## 해결 확인

| 확인 항목 | 이번 결과 |
|---|---|
| 기본 encoder pair와 메인 표 사이 11건 | 해결. 전체 90개 값에서 seed42가 공통 대응 |
| Encoder의 태스크별 시드 혼용 | 해결. 모든 방법·태스크가 main seed42와 일치 |
| Scaling retrieval 집계 혼용 | 해결. I2T/T2I 네 값 평균과 일치 |
| ASIF full retrieval | 17.20%, 메인의 양방향 평균과 일치 |
| ReLATE full retrieval | 약 59.24%, pooling/K512/tau003과 일치 |
| 시드별 값 ↔ mean/std | 정상. 1,294개 3-seed std가 sample std와 호환 |
| std 0.01의 정밀도 문제 | 해결. DTD 및 tau=0.1 Caltech101 재검산 통과 |
| 중복 header 및 중복 key | 없음 |
| NaN/Inf/음수/범위 오류 | 없음 |
| CSA 110K | 추가된 요약/상세 결과 정상 |

## Main ↔ appendix 교차 검증

- Main Table 1/2 ↔ K512 상세: 45개 시드 값 검산 통과.
- Main Table 1/2 ↔ tau003 상세: 45개 시드 값 검산 통과.
- K512 ↔ tau003 상세: 51개 시드 값 검산 통과(val 포함).
- Main ↔ full scaling 상세: 195개 공통 시드 값 검산 통과.
- Main ↔ full scaling summary: 56개 공통 시드별 task 평균 검산 통과.
- K/tau/scaling의 summary ↔ detail: 704개 비교에서 반올림 허용 범위를 넘는 시드별 평균 차이 없음.
- Main ↔ 기본 encoder 상세: 90개 값 검산 통과.
- Encoder summary ↔ detail: 아래의 정상 반올림 1건 외 불일치 없음.
- Macro 보조 CSV: 6개 방법의 task 평균 검산 통과. micro와 구분하여 비교했다.

## 남은 정밀도 차이 — 논문 표시에는 영향 없음

### 1. ReLATE 기본 설정 segmentation 평균

- Pooling ASP / K512 / tau003 CSV: 23.863.
- Scaling full CSV: 23.860.
- 차이: 0.003pp.

앞의 세 CSV는 시드 task 평균 23.76 / 24.15 / 23.68에서 평균을 구한다. Scaling은 더 정밀한 23.757 / 24.147 / 23.677에서 평균을 구한다. 앞의 값들은 뒤의 값을 소수점 두 자리로 반올림한 값과 일치한다. 따라서 집계 전 반올림 자릿수 차이로 설명되며, 논문에서는 모두 **23.9**다.

CSV 숫자까지 완전히 통일하려면 모든 실험의 task 평균을 같은 정밀도의 데이터셋별 원본에서 재생성하는 것이 좋다. 이번에는 원본을 임의로 덮어쓰지 않았다.

### 2. ViT-L + MPNet / ASIF segmentation

- Encoder 요약: 11.8.
- Encoder 상세의 평균: 11.814.
- 요약 CSV가 소수점 한 자리이므로 정상 반올림이다. 논문에서는 모두 **11.8**이다.

자동 검산의 4개 플래그는 1번의 세 쌍 비교와 2번의 한 쌍 비교다. 서로 다른 실험 오류 4건이라는 뜻이 아니다.

## 직접 상세 검산할 수 없는 기존 범위

상세 부재인 요약 11개 행은 그대로다: CSA full seg 1개, ASIF 500 cls/ret/seg 3개, ASIF full cls/ret/seg 3개, ASIF 110K의 4개 태스크. 수치 오류로 세지 않았다. full-data 일부는 main CSV로 대체 검증했고 일치한다. ASIF 110K는 dataset-wise 원본이 없어 aggregate의 시드/mean/std 및 파일 구조까지만 검증했다.

병리와 anchor overlap은 원본을 아직 제공하지 않은 것으로 확인돼 이번 검토에서도 제외했다.

## 검토 산출물

`audit.json`과 CSV 차이 목록은 자동 검산의 원시 결과다. 4개 정상 정밀도 플래그에 대한 해석은 이 문서를 따른다. `latest_review.json`에는 최종 판단, 원본 파일 SHA-256, 확인 범위를 저장했다.

기존 논문에는 아직 이전 수치가 남아 있을 수 있다. 이번 요청은 CSV 재검토이므로 본문·supplementary 재생성이나 커밋·푸시는 수행하지 않았다.
