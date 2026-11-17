# Training protocol

How a PAL alignment checkpoint is trained. Companion to `eval_protocols.md`.
Snippets are **condensed/illustrative**; the actual source files sit alongside
this doc in this folder (file pointers per step are relative to here; the
canonical copies live under `src/`). Evaluation is a separate step
(`eval.py`, see `eval_protocols.md`); training ends at the saved checkpoint.

**One-line summary.** Both encoders are frozen; only the two alignment layers (K
anchors per modality) are trained, by a symmetric CLIP/InfoNCE loss on
extract-once-cached frozen features.

Entry point: `src/train.py` → `AlignmentTrainer.fit()` → `prepare_features()`
(load/extract features, select/pin a layer pair) → `_train_layer_pair()` (build +
train + checkpoint). `train.py`, `alignment_trainer.py`.

---

## 1. Frozen feature extraction (extract-or-load, cached)

`FeatureStore` (`feature_store.py`) extracts features once from the
**frozen** backbones and caches them to disk; later runs/seeds load the cache
(seeds don't change frozen features). For token-level PAL, `pool="none"` keeps the
full token sequence at the pinned layer:

```python
# image: patch tokens at layer_img (DINOv2 ViT-L, L23)  -> (N, P, D)
img_feats = store.get_image_features(loader, lvm_model_name, pool="none", layer_index=23)
# text : caption tokens at layer_txt (RoBERTa-large, L24) -> (N, T, D)  + (N, T) mask
txt_feats = store.get_text_features(loader, llm_model_name, pool="none", layer_index=24)
txt_mask  = store.load_or_build_text_mask(...)   # 1 = real token, 0 = padding
```

- Cache files are `torch.save` dicts `{"features": tensor, "dataframe": df}` (mask:
  `{"mask": tensor}`), e.g. `results/features/<model>-<dataset>-<split>-none_layer-<L>.npy`.
- Image side is **deduplicated** to unique images for train (COCO = 82,783);
  the text side keeps all captions (≈414k). Eval caches disable dedup so
  image/text rows stay 1:1 (see `eval_protocols.md`).
- Backbones are loaded frozen via `load_lvm` / `load_llm`
  (`src/models/backbones/`), never updated.

## 2. Layer selection (or pin)

Which (image-layer, text-layer) pair to align. By default a **mutual-kNN** score
(`compute_score`, Platonic-style) is computed over the layer grid and the
best-aligned pair is chosen; the main configs instead **pin** `(23, 24)` to skip
the search (features are seed-independent, so the pair is stable). After this,
`prepare_features` slices the single chosen layer pair into `PreparedFeatures`.

## 3. The trainable module: PAL alignment layer

`pal.py` — the **only** trainable parameters. K=512 learnable anchors per
modality (unit-normalized at init), CAP pooling at τ = 0.03, projection-free
(`projector_dim=0`):

```python
# token path (B,T,D) -> (B,K) L2-normalized anchor-similarity profile
S   = F.normalize(z, -1) @ F.normalize(self.anchors, -1).T   # (B,T,K) token–anchor cosine
a   = softmax(S / pool_temperature, dim=1)                   # attention over tokens (τ=0.03)
r   = (a * S).sum(dim=1)                                     # (B,K) CAP profile
r   = F.normalize(r, dim=-1)
```

Two independent instances: `alignment_image`, `alignment_text` (anchors are NOT
shared across modalities; the contrastive loss aligns them).

## 4. Objective: symmetric CLIP / InfoNCE

`clip_loss.py` (`CLIPLoss`). Batch of B paired (image, caption) profiles;
in-batch negatives; temperature 0.05. `structure_lambda = 0` for the main PAL, so
the structure-reg term is off (the `+λ·structure_reg` branch is skipped):

```python
img = F.normalize(img_prof, dim=1); txt = F.normalize(txt_prof, dim=1)
logits = img @ txt.T / temperature                 # temperature = 0.05
labels = torch.arange(B, device=logits.device)
loss   = (F.cross_entropy(logits, labels) +        # image→text
          F.cross_entropy(logits.T, labels)) / 2   # text→image
```

## 5. Optimisation loop

`AlignmentTrainer.train()` / `_train_layer_pair()` (`alignment_trainer.py`).

```python
params = list(align_img.parameters()) + list(align_txt.parameters())   # encoders frozen
opt    = AdamW(params, lr=lr, **optimizer_kwargs)                       # lr from LR-finder
for epoch in range(n_epochs):                                          # n_epochs=1000, early-stopped
    perm = torch.randperm(N)                        # shuffle by index (no data copy)
    for i in range(0, N, batch_size):               # batch_size = 4096
        idx = perm[i:i+batch_size]
        img_prof = align_img(img_feats[idx].float().cuda())
        txt_prof = align_txt(txt_feats[idx].float().cuda(), mask=txt_mask[idx])
        loss = clip_loss(img_prof, txt_prof, ...)["overall_loss"]
        opt.zero_grad(); loss.backward()
        clip_gradients(params, clip_grad=1.0); opt.step(); scheduler.step()
    val_loss = validate(...)                         # same loss on the val split
    if val_loss < best: best_weights = deepcopy(state_dict())   # keep best
    early_stopping(val_loss)                          # patience 200
align_*.load_state_dict(best_weights)                 # restore best before saving
```

Key settings (`configs/default.yaml` + the PAL config): optimizer **AdamW**,
scheduler **CosineAnnealingLR**, **LR via LR-finder** (`use_lr_finder`), grad-clip
1.0, warmup 1000 steps (ramps the structure-λ scheduler; no-op at λ=0),
early-stopping patience 200 with **best-val weights restored**. `grad_checkpoint`
is an opt-in VRAM saver (recompute CAP activations in backward) used only for
memory-bound runs (e.g. K=1024 or the projector variant).

## 6. Checkpoint

`save_checkpoint` (`train_utils.py`) writes a self-describing `state_dict`
(anchors + optional projector) tagged with `class_name`, so `AlignmentFactory`
rebuilds the exact layer at eval time. The file is named by the **last** epoch but
holds the **best-val** weights (restored above). Dir embeds the layer pair + seed:
`results/alignment-<llm>-<lvm>-<tag>_seed<N>/(23, 24)_<score>_seed<N>/checkpoints/`.

---

## Hyperparameters (main PAL, token-level, K=512)

| knob | value |
|---|---|
| encoders (frozen) | DINOv2 ViT-L (L23) ⇄ RoBERTa-large (L24) |
| trainable | `alignment_image`, `alignment_text` only |
| anchors K / modality | 512 (unit-norm init) |
| pooling | CAP (ASP), temperature τ = 0.03 |
| projector | none (`projector_dim = 0`, projection-free) |
| loss | symmetric CLIP InfoNCE, temperature 0.05 |
| structure_lambda | 0 (off for main PAL) |
| batch size | 4096 (feature extraction batch 64) |
| optimizer / sched | AdamW / CosineAnnealingLR, LR from LR-finder |
| grad clip | 1.0 |
| epochs / stopping | n_epochs 1000, early-stop patience 200, best-val restored |
| data | COCO train2014 (82,783 images / ≈414k captions) |
| seeds | 42 / 44 / 123 (affect anchor init, shuffle, subsample — not features) |
| hardware | single GPU |

Config: `configs/pal/vitl_roberta/token_k512.yaml` (+ `configs/default.yaml`).
Multi-seed driver: `run_multiseed.sh` (one OS process per seed). Variants reuse
this recipe, changing one axis: `cls_k512*` (CLS mode), `*_struct` (λ>0),
`token_k512_proj512` (projector), `attn_pool_*` (MAP head), K-sweep, data-scale.
