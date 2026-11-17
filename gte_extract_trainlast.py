"""Derive gte-Qwen2 train-last pooled cache FROM the existing none_layer-28 token cache.
READ-ONLY on the source (none_layer-28 untouched). Writes a NEW train-last file.

Verified equivalence (Flickr/coco eval caches): none_layer_28[:, -1, :] == eval-last[:, 28, :]
exactly (max|diff|=0), i.e. the repo's "last" pooling is literally position [:, -1, :].
So train-last[:, 28, :] = train-none_layer-28[:, -1, :]. We build a (N, 29, D) array
(29 hidden states like eval-last) with only layer 28 populated — CSA/ASIF slice [:, 28, :].
mmap load avoids pulling the full 81.5GB tensor into RAM.
"""
import torch, os
STEM = "results/features/Alibaba_NLP_gte_Qwen2_1.5B_instruct-CocoCaptionDataset"
SRC = f"{STEM}-train-none_layer-28.npy"
DST = f"{STEM}-train-last.npy"
LT = 28

assert os.path.exists(SRC), SRC
if os.path.exists(DST):
    raise SystemExit(f"REFUSE: {DST} already exists (not overwriting). Delete manually if intended.")

print(f"load (mmap) {SRC}", flush=True)
d = torch.load(SRC, map_location="cpu", mmap=True, weights_only=False)
feats = d["features"]           # (N, T, D) mmap, single layer 28
df = d["dataframe"]
N, Tk, D = feats.shape
print(f"  src shape={tuple(feats.shape)} dtype={feats.dtype}", flush=True)

last = feats[:, -1, :].clone().to(torch.float16)   # (N, D) — materialize only last token
print(f"  extracted last token: {tuple(last.shape)}", flush=True)
del feats, d

out = torch.zeros((N, LT + 1, D), dtype=torch.float16)   # (N, 29, D)
out[:, LT, :] = last
print(f"  built train-last {tuple(out.shape)} (layer {LT} filled, rest zero)", flush=True)

torch.save({"features": out, "dataframe": df}, DST)
print(f"SAVED {DST}  ({os.path.getsize(DST)/1e9:.1f} GB)", flush=True)
print("DONE", flush=True)
