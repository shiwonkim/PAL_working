"""Render qualitative grounding panels for the selected candidates.
Each row: [original + GT box] | [PAL heatmap] | [mlp heatmap] | [fa heatmap].
Heatmaps = per-patch cosine sim to the phrase, upsampled; argmax marked with '×';
GT box drawn in green. One PNG per candidate + a combined contact sheet.
"""
import json, math, os
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from src.evaluation.grounding import parse_boxes, get_text_templates, _decode_sim, _find_image
from src.evaluation.zero_shot_segmentation import build_vision_encoder, build_language_encoder, load_config
from src.evaluation.grounding import build_method
from src.utils.checkpoint import load_alignment_layer

DEV = torch.device("cuda:0"); LI, LT = 23, 24
B = "results/alignment-sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m"
METHODS = {
    "PAL": (f"{B}-token_k512_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch378.pth", "anchor_codebook"),
    "SAIL": (f"{B}-sail_star_concat_seed44/(23, 24)_0.2873_seed44/checkpoints/checkpoint-epoch219.pth", "linear_perpatch"),
    "FA": (f"{B}-fa_d512_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch206.pth", "fa"),
}
CFG = "configs/pal/vitl_roberta/token_k512.yaml"
IMG_ROOT = "data/flickr30k/images"; ENT = "data/flickr30k_entities"
OUT = "scratch_eval/grounding_panels_sailfa"; os.makedirs(OUT, exist_ok=True)
SEL = json.load(open("/tmp/claude-0/-workspace-PAL/33739186-2e55-4bc2-b275-00bfb58c87d0/scratchpad/fig10_sailfa.json"))

cfg = load_config(CFG)
vm, tr, isz = build_vision_encoder(cfg, DEV); lm, tok = build_language_encoder(cfg, DEV)
n_prefix = int(getattr(vm, "num_prefix_tokens", 1)); templates = get_text_templates("raw")
methods = {}
for nm,(ck,dec) in METHODS.items():
    c = torch.load(ck, map_location="cpu", weights_only=False)
    methods[nm] = build_method(dec, load_alignment_layer(c["alignment_image"],"image",DEV),
                               load_alignment_layer(c["alignment_text"],"text",DEV), cfg)

def heat_and_arg(meth, feats, phrase, W, H):
    with torch.no_grad():
        pf = meth.get_patch_features(feats, DEV, n_prefix).float()
        tf = F.normalize(meth.get_text_features(classnames=[phrase], templates=templates, tokenizer=tok,
            language_model=lm, layer_txt=LT, device=DEV).float().to(DEV), dim=-1)
        sim = _decode_sim(pf, tf)  # (P,1)
    P = sim.shape[0]; h = int(round(math.sqrt(P)))
    m = sim.T.reshape(1,1,h,h).float()
    m = F.interpolate(m, size=(H,W), mode="bilinear", align_corners=False).reshape(H,W).cpu().numpy()
    a = int(m.argmax()); return m, (a % W, a // W)

rows = []
for s in SEL:
    iid, phrase, eid = s["image_id"], s["phrase"], s["eid"]
    boxes,_,_ = parse_boxes(Path(ENT)/"Annotations"/f"{iid}.xml")
    bxs = boxes[eid]
    pil = Image.open(_find_image(Path(IMG_ROOT), iid)).convert("RGB"); W,H = pil.size
    img_t = tr(pil).unsqueeze(0).float().to(DEV)
    with torch.no_grad():
        lo = vm(img_t); feats = lo[list(lo.keys())[LI]].squeeze(0)
    cols = {nm: heat_and_arg(m, feats, phrase, W, H) for nm,m in methods.items()}
    rows.append((s, pil, bxs, cols))

    # per-candidate figure
    fig, ax = plt.subplots(1, 4, figsize=(20,5.5))
    ax[0].imshow(pil); ax[0].set_title(f"{iid}\n\"{phrase}\" [{s['type']}]", fontsize=11)
    for (x1,y1,x2,y2) in bxs: ax[0].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",lw=3))
    ax[0].axis("off")
    for k,nm in enumerate(["PAL","SAIL","FA"]):
        m,(ax_,ay_) = cols[nm]
        ax[k+1].imshow(pil); ax[k+1].imshow(m, alpha=0.55, cmap="jet"); ax[k+1].axis("off")
        for (x1,y1,x2,y2) in bxs: ax[k+1].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",lw=2.5))
        inb = any(x1<=ax_<=x2 and y1<=ay_<=y2 for (x1,y1,x2,y2) in bxs)
        ax[k+1].scatter([ax_],[ay_], c=("lime" if inb else "red"), s=260, marker="x", linewidths=4)
        ax[k+1].set_title(f"{nm}  {'HIT' if inb else 'MISS'}", color=("green" if inb else "red"), fontsize=13, fontweight="bold")
    plt.tight_layout(); fp=f"{OUT}/cand_{iid}_{eid}.png"; plt.savefig(fp,dpi=90,bbox_inches="tight"); plt.close()
    print("saved", fp, flush=True)

# contact sheet (10 rows x 4 cols)
fig, ax = plt.subplots(len(rows), 4, figsize=(18, 4.2*len(rows)))
for r,(s,pil,bxs,cols) in enumerate(rows):
    ax[r,0].imshow(pil); ax[r,0].set_ylabel(f"{s['image_id']}\n\"{s['phrase']}\"", fontsize=9)
    for (x1,y1,x2,y2) in bxs: ax[r,0].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",lw=2))
    ax[r,0].set_xticks([]); ax[r,0].set_yticks([])
    if r==0: ax[r,0].set_title("image + GT", fontsize=12)
    for k,nm in enumerate(["PAL","SAIL","FA"]):
        m,(ax_,ay_)=cols[nm]
        ax[r,k+1].imshow(pil); ax[r,k+1].imshow(m,alpha=0.55,cmap="jet")
        for (x1,y1,x2,y2) in bxs: ax[r,k+1].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",lw=2))
        inb=any(x1<=ax_<=x2 and y1<=ay_<=y2 for (x1,y1,x2,y2) in bxs)
        ax[r,k+1].scatter([ax_],[ay_],c=("lime" if inb else "red"),s=150,marker="x",linewidths=3)
        ax[r,k+1].axis("off")
        if r==0: ax[r,k+1].set_title(nm, fontsize=12)
plt.tight_layout(); plt.savefig(f"{OUT}/contact_sheet.png", dpi=80, bbox_inches="tight"); plt.close()
print("saved contact sheet", flush=True); print("DONE", flush=True)
