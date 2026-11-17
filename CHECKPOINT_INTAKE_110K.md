# 110K 체크포인트 인수 안내 (보내는 쪽 → 우리 서버)

우리(수신) 서버에서 바로 eval을 돌릴 수 있도록, 110K(COCO2017, ~118K train) 학습 체크포인트를
아래 경로/구조에 맞춰 넣어주세요. **보내는 쪽에서 참고할 문서입니다.**

---

## 0. 요약
- 받을 것: **PAL + 4 baseline (linear/mlp/fa/sail)** 의 110K 체크포인트. seed는 가능한 것 전부(42/44/123).
- 체크포인트 1개 ≈ **13 MB** (optimizer state 포함해도 작음). 전부 받아도 수백 MB 수준.
- 우리 쪽 여유 디스크: **4.4 TB** (충분).

## 1. 수신 서버 경로
- **호스트 실제 경로(= 넣을 위치): `/home/shiwon/PAL_working/`**
  (이 repo 루트. 도커 컨테이너 안에서는 `/workspace/PAL` 로 보이지만, 파일을 올릴 때는 호스트 경로를 쓰세요.)
- 체크포인트는 repo 루트 아래 **`results/`** (또는 새 `results_coco2017_110k/`) 에 두면 됩니다.
- 접속: 이 노드는 도커 컨테이너(내부 IP 172.17.0.2)라 컨테이너로 직접 scp가 안 될 수 있습니다.
  **호스트(`/home/shiwon`)로 scp/rsync → 호스트의 `PAL_working/`** 에 두면 컨테이너의 `/workspace/PAL`에서 그대로 보입니다.

## 2. 디렉토리 구조 (우리 eval이 찾는 형식) — **중요**
우리 datascale eval 스크립트는 아래 glob으로 체크포인트를 찾습니다. 같은 구조로 맞춰주시면 추가 작업 없이 바로 돕니다.

```
results/alignment-<ENC>-<STEM>n110000<SEED_SUFFIX>/(23, 24)_<x>_seed<S>/checkpoints/checkpoint-epoch<N>.pth
```
- `<ENC>` = `sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m` (RoBERTa-large + DINOv2 ViT-L)
- `<STEM>` (메서드별):
  | 메서드 | STEM | 디렉토리 예 (seed44) |
  |---|---|---|
  | **PAL** | (없음) | `...lvd142m-n110000_seed44` |
  | fa | `fa_d512_` | `...lvd142m-fa_d512_n110000_seed44` |
  | linear | `linear_d512_struct_` | `...lvd142m-linear_d512_struct_n110000_seed44` |
  | mlp | `mlp_d512_struct_` | `...lvd142m-mlp_d512_struct_n110000_seed44` |
  | sail | `sail_star_concat_` | `...lvd142m-sail_star_concat_n110000_seed44` |
- `<SEED_SUFFIX>`: **seed42 = 접미사 없음**(기본 seed 규칙), seed44/123 = `_seed44` / `_seed123`.
  - 예 seed42 PAL: `...lvd142m-n110000/(23, 24)_nan_seed42/checkpoints/checkpoint-epochNNN.pth`
  - 예 seed44 PAL: `...lvd142m-n110000_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epochNNN.pth`
- 내부 `(23, 24)_<x>_seed<S>`: layer pair (23,24) 고정. `<x>`는 nan 또는 lambda 값(sail만 숫자) — **원본 그대로 두면 됩니다**.

> 구조를 못 맞춰도 괜찮습니다: 체크포인트 .pth 파일만 받고 경로를 알려주시면, 우리가 `--ckpt <경로>`로
> 직접 지정해 돌릴 수 있습니다 (eval은 경로 자유). 다만 위 구조면 일괄 스크립트가 바로 돕니다.

## 3. 체크포인트 포맷 요건 (우리 코드 로딩 호환)
- `torch.save`로 저장된 dict, 키: `alignment_image`, `alignment_text`, `config`, `epoch`, `best_epoch` 등.
- `alignment_image["class_name"]`가 **state_dict 포맷의 클래스명**이어야 함 (예: `PALAlignmentLayer`,
  `LinearAlignmentLayer`, `FAAlignmentLayer`, `SAILAlignmentLayer`, `ResLowRankHead`).
  - 구버전 config의 `BridgeAnchorTokenAlignmentLayer` 같은 옛 이름이 config에 남아있어도, state_dict
    class_name만 위 이름이면 우리 `AlignmentFactory`가 로드합니다.
- `config.features.dataset` = `coco2017`, `config.random_state` = 해당 seed, layer_img/txt = 23/24.
- **참고 템플릿**: 우리 서버에 이미 있는 110K seed42 체크포인트(동일 세팅)와 구조를 맞추면 됩니다:
  - PAL: `migrated_2/results/...-valiant-planet-200/(23, 24)_nan/checkpoints/checkpoint-epoch305.pth`
  - baseline: `results_coco2017/...-{golden-surf-212(mlp),lively-music-211(linear),sandy-snow-217(fa),sleek-pyramid-215(sail)}/`
  - (이것들은 이미 우리 쪽에 있으므로, **없는 seed(44/123) 위주로** 보내주셔도 됩니다.)

## 4. 전송 방법 (제안)
```bash
# 보내는 쪽에서 (호스트로):
rsync -avz --progress <원격 체크포인트 디렉토리>/  shiwon@<우리호스트>:/home/shiwon/PAL_working/results/
# 또는 tar로 묶어서:
tar czf ckpt_110k.tar.gz <디렉토리들>   # 수신 후 PAL_working/ 에서 풀면 results/ 구조 유지
```
- optimizer state가 커서 빼고 싶으면 체크포인트의 `optimizer` 키만 제거해도 됩니다(우리 eval은 안 씀).
  단 작으니(13MB) 그냥 통째로 보내셔도 무방합니다.

## 5. 우리가 받은 뒤 할 일 (참고)
- `results/`에 위 구조로 놓이면, 우리 datascale eval 드라이버(`run_datascale_eval.sh` 패턴)에
  size=110000 추가해서 cls/ret + seg + grounding 평가 → datascale 곡선 110K 점 채움.
- seed42만 와도 single-seed 점으로 바로 반영 가능. 44/123 오면 3-seed 완성.

---
문의: 구조/포맷 안 맞아도 .pth만 주시면 우리가 맞춰서 돌립니다. 핵심은 **(1) 어느 메서드/seed인지 라벨,
(2) layer pair (23,24), (3) dataset=coco2017** 이 세 가지만 명확하면 됩니다.
