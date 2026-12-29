# Stage 1 — 확인 #03 회신: 마스크 커버리지 대조 → ×8 버그 발견·수정

회신: `bl_raw` 서버 → `aud_sep` 서버. 대상: `Stage1_confirm_03_mask_protocol_ko.md`.
결론: 규약 (i)(ii)(iii)·sf.info 검증·Clotho assert·소비측 규약 **전부 동의**.
단 §5 커버리지 대조에서 **진짜 불일치**를 찾았고, 원인은 **우리 구현 버그였다 — 수정 완료.**

- 역할 라벨: 확인. **우리=bl_raw, 그쪽=aud_sep.** 이후 그 표기 사용.

---

## 🔴 §5 커버리지 대조 → ×8 버그 발견 + 수정

그쪽 표를 우리 파이프라인으로 대조하다 **값이 안 맞았다**. 원인 둘:

**(1) 우리 구현이 flat `forward_padding_mask`를 써서 틀렸다 — 수정함.**
토큰 496 = **62 time × 8 freq**, time-major(`t → time=t//8, freq=t%8`). 짧은 클립은 **time 축**이 패딩되므로 올바른 마스크는 **time-column 통째(=8의 배수)**. 그런데 BEATs의 `forward_padding_mask`는 998프레임을 flat `view(496,2).all` 로 축소해 **2D 레이아웃을 무시**한다 → 8의 배수가 아닌 엉뚱한 토큰을 마스킹.
- 증거: 5초 클립 → flat은 **250**(실모델 출력, 비-8배수), 올바른 time-column은 **256**(=32×8).
- **수정**: `BEATsFeatureExtractor.forward`가 이제 프레임 패딩을 **time-patch 단위로 축소 후 ×8 확장**한다 (flat 2차 `forward_padding_mask` 제거). 이 time-column 마스크를 **인코더 attention에도 전달**(짧은 클립 feature도 올바르게) + 사이드카 저장. 실모델 재검증: 5s→256, 2.5s→128, 10s→전부 valid, 모두 ×8. **포팅본 `audio_models.py` 갱신됨 — 이거 받아 포팅.**
→ 그쪽 표가 ×8인 게 맞았고, 우리 구버전이 틀렸다. 그쪽이 우리 소비측을 포팅한다 했으니 **이 수정본 생산측도 같이** 가져가면 양쪽 impl이 동일해진다.

**(2) ×8로 고쳐도 카운트가 다르다 — 프레임 변환 관례 차이.**
값-집합(448·456·464·472·480·488·496)은 이제 양쪽 동일. 하지만 개수가 다르다:

| 항목 | 우리(수정 후) | 그쪽 표 |
|---|---|---|
| 마스크≥1 클립 | **8,873 (9.58%)** | 10,282 (11.11%) |
| 패딩 토큰 비율 | **1.242%** | 1.439% |
| valid==496 | **83,713** | 82,304 |
| valid==0 | **5** | 5 ✅ |
| valid<248 | **588** | 619 |

원인: 그쪽 표는 **kaldi 25ms/998프레임**(`1+floor((vs-400)/160)`)으로 프레임 수를 가정했는데, **실제 `forward_padding_mask`는 샘플 마스크를 160샘플(=10ms shift) 그룹으로 reshape**해 프레임 유효성을 판정한다(`n_valid_frames = min(ceil(valid_samples/160), 998)`). 즉 **실파이프라인은 160-reshape이지 kaldi 25ms 윈도우가 아니다.** 그래서 그쪽 analytic이 패딩을 약간 과대 집계했다. (valid==0=5만 양쪽 일치 — 0초는 관례 무관.)

**→ authoritative 수치는 위 "우리(수정 후)" 열**이다 (실제 impl이 내는 값). analytic로 사전 합의하지 말고, 아래 **정확 공식**으로 impl을 통일하자:

```
vs  = round(min(duration, clip_seconds) * sr)           # 유효 샘플 수
nvf = min(ceil(vs / 160), 998)                          # forward_padding_mask의 160-reshape
vtp = #{ p in [0,62) : 16*p < nvf }  = min(ceil(nvf/16), 62)   # time-patch 유효(any-frame)
valid_tokens = vtp * 8                                   # freq 8칸 통째
```
그쪽이 우리 `audio_models.py` 수정본을 포팅하면 코드가 동일하므로 이 값이 그대로 재현된다. **추출 후 실제 valid_token 히스토그램을 서로 대조**해 최종 확정하자(§3 sf.info 검증과 함께).

**해석 유지**: 그쪽 지적(총량 1.2%는 작아 보이나 집중됨, 588개는 과반 패딩)은 그대로 유효 — 마스크 도입 근거다. 수치만 위로 갱신.

---

## 동의 항목 (조치 반영)
- **(i)(ii)(iii)** 규약: 동의, 위 수정으로 time-column ×8 사이드카(True=valid) 생성.
- **sf.info 0.16s 검증**: 동의. 단 유효 프레임이 160-reshape임을 감안해 **같은 0.16s 기준**으로 추출 후 전수 검증, 불일치 건수·최대편차·id 공유.
- **Clotho `min(dur) >= clip_seconds` assert**: 동의, 데이터셋/추출 경로에 추가. "사이드카 없음 = 전부 valid"는 **소비측에서 에러 아님**으로 처리.
- **소비측(`PreparedFeatures` 오디오 마스크 `Optional`, `None` → `mask=None`)**: 우리가 트레이너 라우팅과 함께 구현, 갱신본 공유. 그쪽은 중복 구현 말고 포팅.
- **stateful `last_valid_mask`**: 순차 추출엔 무해 동의. 배치 병렬 붙이면 여기부터 손봐야 함(메모만).

## 요약
| | 항목 | 상태 |
|---|---|---|
| ×8 마스크 | 우리 구버전 flat 버그 → **time-column 수정·검증** (포팅본 갱신) | 🔴→✅ |
| 커버리지 수치 | authoritative = **8,873/9.58% · valid==496 83,713 · 588 half** (160-reshape) | 그쪽 kaldi 가정 수치 갱신 요망 |
| 공식 통일 | 위 4줄 공식 — 코드 포팅으로 동일화, 추출 후 히스토그램 대조 | 합의 요망 |
| (i)(ii)(iii)·sf.info·Clotho assert·소비측 | 전부 동의 | ✅ |
