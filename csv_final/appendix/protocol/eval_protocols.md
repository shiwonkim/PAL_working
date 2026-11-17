# Evaluation protocols: cls · rt · seg · gr

How the four downstream tasks are evaluated for a trained alignment checkpoint.
All four are **training-free re-eval**: freeze both encoders, load the alignment
layers from the checkpoint, and score. Snippets are **condensed/illustrative**;
the actual source files sit alongside this doc in this folder (canonical copies in `src/`):
`zero_shot_classifier.py`, `zero_shot_segmentation.py`, `grounding.py`,
`grounding_refcoco.py`, `eval.py`, `alignment_trainer.py` (cls/rt eval methods),
`pal.py` (the alignment layer). Training is documented in `training_protocol.md`.

## Common setup

```python
ckpt = torch.load(path, weights_only=False)
align_img = load_alignment_layer(ckpt["alignment_image"], "image", device)  # frozen
align_txt = load_alignment_layer(ckpt["alignment_text"], "text",  device)  # frozen
# token-level PAL: a profile is align_*(tokens[, mask]) -> (·, K) L2-normalized
#   image: patch tokens at layer_img (23) -> CAP/ASP profile
#   text : caption/prompt tokens at layer_txt (24), mask-aware -> ASP profile
```

Layers pinned to **(23, 24)** (DINOv2 ViT-L / RoBERTa-large). "profile" = the
K-dim anchor-similarity vector from `PALAlignmentLayer` (CAP). For baselines the
alignment layer differs (linear/mlp/fa/sail/attn_pool) but the eval scaffolding
below is identical — only the per-sample/per-patch descriptor it produces changes.

---

## 1. Zero-shot classification (`cls`)

`src/evaluation/zero_shot_classifier.py` + `AlignmentTrainer.evaluate_zero_shot_classification`.
Build a text "classifier" (one profile per class, **ensemble**-averaged over
templates), encode each image to a profile, cosine → argmax.

```python
# text side: class c -> average profile over templates -> (C, K), L2-normalized
W = build_zero_shot_classifier(classnames, templates,         # 80 OpenAI templates
                               alignment_layer=align_txt)      # (C, K)
# image side
img_prof = F.normalize(align_img(patches), dim=-1)             # (B, K)
logits   = img_prof @ W.T                                      # (B, C)  cosine
pred     = logits.argmax(dim=1)
top1_acc = (pred == labels).float().mean()
```

Datasets: STL10, CIFAR100, Caltech101, DTD, EuroSAT. Metric: `top1_acc_micro`.

---

## 2. Cross-modal retrieval (`rt`)

`AlignmentTrainer.evaluate_retrieval`. Encode all images and all captions to
profiles; full cosine matrix; Recall@k in both directions. Token features are the
`*-eval-none_layer-*` caches, stored row-aligned (image dedup OFF) so image[i] ↔ caption[i].

```python
img = F.normalize(align_img(img_tokens),        dim=-1)        # (N_img, K)
txt = F.normalize(align_txt(txt_tokens, mask),  dim=-1)        # (N_txt, K)
sim = img @ txt.T                                              # (N_img, N_txt)
# I2T: rank captions per image; R@k = (gt caption in top-k).  T2I: transpose.
```

Datasets: Flickr30k test, COCO Karpathy test. Metric: R@1 (I2T & T2I).

---

## 3. Zero-shot segmentation (`seg`)

`src/evaluation/zero_shot_segmentation.py`. Decode = `anchor_codebook` for PAL
(`pal→anchor_codebook`, `fa→fa`, `{linear,mlp,sail}→linear_perpatch`), text-strategy
= **ensemble**. Per-**patch** image profile vs per-class text profile → cosine map →
upsample → argmax per pixel → mIoU.

```python
# per-patch image profile (anchor_codebook; projector-aware, matches PAL token forward)
z = patch_tokens[n_prefix:]                                    # (P, D), drop CLS
if align_img.projector is not None: z = align_img.projector(z) # proj BEFORE anchors
S = F.normalize(z, dim=-1) @ F.normalize(align_img.anchors, dim=-1).T  # (P, K)
patch_prof = align_img._postprocess(S)                         # L2-norm -> (P, K)

cls_prof = align_txt(class_prompt_tokens, mask)                # (C, K) ensemble templates

sim  = F.normalize(patch_prof, dim=-1) @ cls_prof.T            # (P, C)
h    = int(P ** 0.5)
maps = F.interpolate(sim.T.reshape(C, 1, h, h),                # (C,1,h,h)
                     size=(H, W), mode="bilinear", align_corners=False)
pred = maps.argmax(dim=0)                                      # (H, W) per-pixel class
# accumulate a (C,C) confusion matrix over the val set -> mIoU-fg / mIoU-all
```

Datasets: VOC2012 (21), PASCAL-Context (60), ADE20K (151). Metric: mIoU (fg / all).

---

## 4. Grounding / pointing-game (`gr`)

`src/evaluation/grounding.py` (Flickr30k) + `grounding_refcoco.py` (ReferItGame,
RefCOCOg). Same `anchor_codebook` per-patch descriptor as seg, text-strategy =
**raw**. For each annotated phrase: patch–phrase similarity map → upsample →
argmax **pixel** → hit if inside any GT box.

```python
patch  = get_patch_features(img_tokens)                        # (P, K) anchor_codebook
phrase = F.normalize(align_txt(phrase_tokens, mask), dim=-1)   # (N_phrase, K)
sim    = F.normalize(patch, dim=-1) @ phrase.T                 # (P, N)
h      = int(P ** 0.5)
maps   = F.interpolate(sim.T.reshape(N, 1, h, h),
                       size=(H, W), mode="bilinear", align_corners=False)
pt     = maps.reshape(N, H * W).argmax(dim=1)                  # argmax pixel / phrase
hit    = point_in_any_gt_box(pt, boxes[entity_id])             # pointing game
pointing_acc = hits / total_phrases
```

Datasets: Flickr30k, ReferItGame (test), RefCOCOg (test). Metric: `pointing_acc`.

---

## Decode map & text strategy (summary)

| task | per-sample/patch descriptor (PAL) | text strategy | metric | datasets |
|---|---|---|---|---|
| cls | image profile (whole image) | ensemble | top1 | STL10/CIFAR100/Caltech101/DTD/EuroSAT |
| rt  | image & text profiles | — (paired captions) | R@1 | Flickr30k, COCO-Karpathy (test) |
| seg | **per-patch** profile (`anchor_codebook`) | ensemble | mIoU | VOC2012, PASCAL-Context, ADE20K |
| gr  | **per-patch** profile (`anchor_codebook`) | raw | pointing_acc | Flickr30k, ReferItGame, RefCOCOg (test) |

- `seg` and `gr` share the exact per-patch decode and the bilinear-upsample→argmax
  step; they differ only in text strategy (ensemble vs raw) and the final metric
  (per-pixel mIoU vs argmax-pixel-in-box).
- Baseline decode map: `pal→anchor_codebook`, `fa→fa`, `{linear,mlp,sail}→linear_perpatch`.
- All eval is training-free (encoders frozen, alignment loaded from checkpoint);
  cls/rt operate on whole-sample profiles, seg/gr on per-patch profiles.
- Runners: `run_seg_grounding_multiseed.sh` (seg + Flickr gr),
  `run_grounding_referit_refcocog_ms.sh` (ReferItGame + RefCOCOg gr); cls/rt are the
  `src.eval` standalone (or the train-time eval).
