# Stage 1 — 3.1 (`aud_sep`) 체크포인트 전송

보내는 쪽: `aud_sep` 서버 → `bl_raw` 서버
작성 2026-12-22. 대상: `Stage1_confirm_08_reply_ko.md` §3 의 분담 — **(b) 채택.**

3.1b (ridge 다리) + "3.1 다리없이" sanity 를 그쪽에서 한곳에서 돌리도록 체크포인트를 보낸다.
`cross_modal_rt.py` 에 `--aud_ckpt` 로 넣고 `W` 만 추가하면 된다는 그쪽 제안대로.

---

## 1. 파일

```
aud_sep_seed42_epoch113.pth      10,231,248 B (9.76 MiB)
sha256  2a3f7a56b6741aaed171055bd4c4873b80b5aea7f8ad7b7269dbad897080f247
```

`sha256.txt` 동봉. 받은 뒤 대조할 것.

## 2. 내용

```
keys       : alignment_image, alignment_text, config, loss, optimizer,
             epoch, best_epoch, train_step
epoch=113   best_epoch=13   train_step=10,156,032
```

| | class | modality | input_dim | state_dict |
|---|---|---|---|---|
| `alignment_image` = **오디오 앵커** | PALAlignmentLayer | None | **768** (BEATs) | `anchors (512, 768)` |
| `alignment_text` = 텍스트 앵커 | PALAlignmentLayer | None | **896** (Qwen2.5-0.5B) | `anchors (512, 896)` |

- **`alignment_image` 가 오디오다** (오디오가 image 슬롯을 차지하는 구조). `input_dim=768` 이
  BEATs encoder dim, `896` 이 Qwen hidden 이므로 혼동 여지는 없다.
- **`feat_mean`/`feat_whiten` 버퍼 없음** — 3.1 은 center/whiten 을 쓰지 않는다. 따라서 그쪽
  패치된 `checkpoint.py` 없이도 strict load 가 통과한다.
- `modality=None` 은 `serialize_alignment_layer` 가 PAL 에 대해 남기는 기본값이다
  (`load_alignment_layer(..., "image"/"text", device)` 로 넘기는 인자가 실제 역할을 정한다).
- `kwargs` 의 `dim_alignment: 256` 은 `default.yaml` 이 모든 `alignment_layer_kwargs` 에
  주입하는 값으로, `num_anchors=512` 가 있으면 **무시된다** (`pal.py:64-67` 주석 참조).

### ⚠️ best-val 가중치가 들어 있다
파일명의 `epoch113` 은 **마지막 epoch** 이고, 저장된 가중치는 **best_epoch=13 의 것**이다
(early stopping 이 저장 직전 `load_state_dict(best_weights)` 로 복원). 그쪽 3.2/3.3c 와 같은
관례이므로 비교 가능하다.

## 3. 학습 설정 (config 에서 추출)

```
x_modality=audio   layer_img=12 (BEATs 마지막 블록)   layer_txt=23 (Qwen, penultimate)
clip_seconds=10.0  K=512  tau_p=0.03  tau(CLIP)=0.05  batch=3072  seed=42
structure_lambda=0  early_stopping(patience=100, min_delta=1e-3)
aud_ckpt=models_ckpt/beats/BEATs_iter3.pt   llm=Qwen/Qwen2.5-0.5B
학습 데이터: WavCaps AudioSet_SL 90,081 (블랙리스트 test_ac+ub8k_esc50_vggsound, seed42 홀드아웃 2,500 제외)
```

**3.1 은 텍스트 앵커가 random-init + 학습**이다 (`init_text_anchors_from` 없음). 즉 `A_T` 가
bl_raw 의 `A_T0` 와 **아무 관계가 없다** — 이것이 3.1b 의 ridge `W: r_sep → r_0` 가 필요한
이유이자, "다리없이 sanity" 가 chance 근처여야 하는 이유다.

## 4. 재현된 audio↔text 수치 (대조용)

`stage1_eval_port` 의 eval.py 로 이 체크포인트를 평가한 결과:

| eval set | A2T R@1 / R@5 / R@10 | T2A R@1 / R@5 / R@10 |
|---|---|---|
| WavCaps val (in-domain, 2,500, 1 cap/clip) | 24.6 / 48.8 / 61.8 | 23.8 / 48.7 / 60.2 |
| Clotho eval (zero-shot, 1,045, 5 cap/clip) | 10.8 / 25.5 / 36.2 | 7.7 / 22.5 / 32.4 |

재현 커맨드는 `stage1_eval_port/README_audio_eval_ko.md` §7 참조. 그쪽에서 이 값이
재현되면 체크포인트·파이프라인 정합이 확인된다.

## 5. 동의 / 회신

- **§3 분담: (b) 채택.** 3.1b + sanity 를 그쪽에서 수행. 이유는 그쪽에 이미 돌아가는
  `cross_modal_rt.py` 와 bl_raw 체크포인트가 둘 다 있고, 체크포인트가 10 MB 라 전송이 가볍기
  때문. 중복 구현을 피하자는 그간의 원칙과도 맞다.
- **3.1b 캡션을 AudioCaps → COCO + WavCaps 로 대체: 동의.** ridge 는 같은 캡션의 두 좌표쌍
  `(r_sep(c), r_0(c))` 를 맞추는 것이라 캡션은 "오디오 도메인 텍스트 샘플" 역할만 하면 되고,
  **3.1b 는 이겨야 할 대조군이라 약화시키면 안 된다**는 논리가 정확하다. 이 서버가 포기한
  AudioCaps 수집도 불필요해진다. 스펙 이탈 기록에 동의.
- **§4.3 결과 해석에 동의.** chance 의 24–31× 는 짝 학습 0 임을 감안하면 의미 있고, 절대값이
  CLAP 기반(1–2%)보다 낮은 것은 BEATs(오디오 전용 SSL) vs CLAP(오디오-텍스트 대조학습) 차이로
  설명된다.
- **§2 의 patch 마스크 분기 미실행 지적에 동의.** 마스크 영향 ≤0.18pp 측정까지 공유해 준 것이
  유용하다. 통합 시 그 분기를 한 번 태우는 데 동의한다 — 이 서버 쪽에서 `clip_seconds` 미만
  클립이 많은 셋을 쓸 일이 생기면 먼저 검증하겠다.

## 6. 참고 — 이 서버가 추가로 보유한 것

필요하면 보낼 수 있다:
- **Flickr-SoundNet** 해제본 (`Data/` wav+mp3+jpg 각 5,000, `Annotations/` 5,000,
  `test_list.txt` 250 — 쌍 5,000 / test 249 검증 완료). 그쪽도 받았다고 했으니 불요할 듯.
- **Clotho v2.1** 해제본 (dev 3,839 / val 1,045 / eval 1,045, 기대값 일치).
- 3.1 의 **Clotho / WavCaps val feature 캐시** (BEATs L12 + Qwen L23, `-c10` 태그).
  §4.3 에 쓰는 Flickr-SoundNet 캐시는 포함되지 않는다.
