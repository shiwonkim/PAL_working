"""BEATs 체크포인트의 cfg를 덤프한다 — 오디오 파이프라인 산정의 전제.

왜 필요한가: microsoft/unilm 의 `BEATsConfig` 는 `input_patch_size` 기본값이 -1 이고
소스 어디에도 iter3 의 실제 값이 없다. 토큰 수 / 임베딩 차원 / 레이어 수가 전부
체크포인트의 `cfg` 에만 있으므로, 추측하지 말고 여기서 읽는다.

  python inspect_beats_ckpt.py /path/to/BEATs_iter3.pt

10초 16kHz 기준 토큰 수까지 같이 계산해서 출력한다 (kaldi snip_edges=True 가정:
frames = 1 + (160000 - 400) // 160 = 998, mel bins = 128).
"""
import sys
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
sd = torch.load(CKPT, map_location="cpu")
print("top-level keys:", list(sd.keys()))

cfg = sd.get("cfg")
if cfg is None:
    sys.exit("이 체크포인트에는 'cfg' 가 없다 — 배포본을 확인할 것")
cfg = dict(cfg)

KEYS = ("input_patch_size", "embed_dim", "encoder_embed_dim", "encoder_layers",
        "encoder_attention_heads", "encoder_ffn_embed_dim", "layer_norm_first",
        "conv_bias", "finetuned_model", "predictor_class", "layerdrop")
print("\n-- cfg (핵심) --")
for k in KEYS:
    if k in cfg:
        print(f"  {k:26s} = {cfg[k]}")
extra = {k: v for k, v in cfg.items() if k not in KEYS}
print("\n-- cfg (나머지) --")
for k in sorted(extra):
    print(f"  {k:26s} = {extra[k]}")

P = cfg.get("input_patch_size")
D_in = cfg.get("embed_dim")
D_enc = cfg.get("encoder_embed_dim")
L = cfg.get("encoder_layers")
if isinstance(P, int) and P > 0:
    frames, mels = 998, 128                     # 10s @16k, kaldi 25/10ms
    t_time = (frames - P) // P + 1
    t_freq = (mels - P) // P + 1
    print(f"\n-- 10초 클립 산정 (frames={frames}, mels={mels}, patch={P}) --")
    print(f"  tokens   = {t_time} x {t_freq} = {t_time * t_freq}")
    print(f"  conv out = {D_in}  ->  encoder dim = {D_enc}"
          f"{'  (post_extract_proj 적용)' if D_in != D_enc else '  (proj 없음)'}")
    print(f"  layer_results 항목 수 = 1 + {L} = {1 + L}  (index 0 = embedding)")
    n = t_time * t_freq
    gb = 49838 * n * D_enc * 2 / 1024 ** 3
    print(f"\n  train 49,838 x {n} x {D_enc} fp16 토큰 캐시 = {gb:.1f} GB")
else:
    print(f"\n!! input_patch_size = {P} — 유효하지 않다. 체크포인트를 확인할 것")

# state_dict 쪽에서 교차 검증
msd = sd.get("model", sd)
for k in ("patch_embedding.weight", "post_extract_proj.weight", "layer_norm.weight"):
    if k in msd:
        print(f"  [state_dict] {k}: {tuple(msd[k].shape)}")
print("BEATS_CKPT_INSPECT_DONE")
