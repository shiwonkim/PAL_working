"""Mine Flickr30k-Entities pointing-game examples for a main-text qualitative figure.
Finds phrases where: (a) PAL argmax inside GT box, (b) baseline argmax OUTSIDE GT box,
(c) the query phrase's entity TYPE is UNIQUE in the image (no other same-category entity
-> no 'another valid instance' objection). Ranks by how far the baseline miss is from the box.

Reuses grounding.py internals. Records per-phrase argmax for PAL + baselines. Flickr only.
Output: scratch_eval/grounding_fig_candidates.json (+ printed shortlist).
"""
import json, math, re, os
from pathlib import Path
import torch, torch.nn.functional as F
from PIL import Image
from src.evaluation.grounding import (
    parse_boxes, parse_phrases, get_text_templates, _decode_sim, _find_image, load_ids_from_txt)
from src.evaluation.zero_shot_segmentation import build_vision_encoder, build_language_encoder, load_config
from src.evaluation.grounding import build_method
from src.utils.checkpoint import load_alignment_layer
from loguru import logger

DEV = torch.device("cuda:0")
LI, LT = 23, 24
B = "results/alignment-sentence_transformers_all_roberta_large_v1-vit_large_patch14_dinov2.lvd142m"
METHODS = {  # name -> (ckpt, decode)
    "pal": (f"{B}-token_k512_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch378.pth", "anchor_codebook"),
    "sail": (f"{B}-sail_star_concat_seed44/(23, 24)_0.2873_seed44/checkpoints/checkpoint-epoch219.pth", "linear_perpatch"),
    "fa":  (f"{B}-fa_d512_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch206.pth", "fa"),
    "mlp": (f"{B}-mlp_d512_struct_seed44/(23, 24)_nan_seed44/checkpoints/checkpoint-epoch400.pth", "linear_perpatch"),
}
CFG = "configs/pal/vitl_roberta/token_k512.yaml"
IMAGE_ROOT = "data/flickr30k/images"
ENT = "data/flickr30k_entities"

def phrase_types(sent_path):
    """eid -> set of TYPEs across the sentences (to判定 category uniqueness)."""
    types = {}
    for line in open(sent_path):
        for eid, typ in re.findall(r"/EN#(\d+)/([a-z]+)\s", line):
            types.setdefault(eid, set()).add(typ)
    return types

def main():
    cfg = load_config(CFG)
    vm, tr, isz = build_vision_encoder(cfg, DEV)
    lm, tok = build_language_encoder(cfg, DEV)
    n_prefix = int(getattr(vm, "num_prefix_tokens", 1))
    templates = get_text_templates("raw")

    methods = {}
    for name, (ck, dec) in METHODS.items():
        ckpt = torch.load(ck, map_location="cpu", weights_only=False)
        ai = load_alignment_layer(ckpt["alignment_image"], "image", DEV)
        at = load_alignment_layer(ckpt["alignment_text"], "text", DEV)
        methods[name] = build_method(dec, ai, at, cfg)
        logger.info(f"loaded {name} ({dec})")

    ids = load_ids_from_txt(Path("data/flickr30k/test.txt"))
    cands = []
    for i, image_id in enumerate(ids):
        ann = Path(ENT) / "Annotations" / f"{image_id}.xml"
        sent = Path(ENT) / "Sentences" / f"{image_id}.txt"
        if not ann.exists() or not sent.exists():
            continue
        boxes, _, _ = parse_boxes(ann)
        etypes = phrase_types(sent)
        # entity-type counts in this image (over entities that HAVE boxes)
        type_entities = {}
        for eid in boxes:
            for t in etypes.get(eid, []):
                type_entities.setdefault(t, set()).add(eid)
        phrases = [(eid, txt) for eid, txt in parse_phrases(sent) if eid in boxes]
        if not phrases:
            continue
        pil = Image.open(_find_image(Path(IMAGE_ROOT), image_id)).convert("RGB")
        W, H = pil.size
        img_t = tr(pil).unsqueeze(0).float().to(DEV)
        with torch.no_grad():
            lvm_out = vm(img_t)
            lk = list(lvm_out.keys())[LI]
            feats = lvm_out[lk].squeeze(0)
            args = {}  # method -> argmax (x,y) per phrase
            for name, meth in methods.items():
                pf = meth.get_patch_features(feats, DEV, n_prefix).float()
                tf = F.normalize(meth.get_text_features(
                    classnames=[t for _, t in phrases], templates=templates, tokenizer=tok,
                    language_model=lm, layer_txt=LT, device=DEV).float().to(DEV), dim=-1)
                sim = _decode_sim(pf, tf)
                P, N = sim.shape
                h = int(round(math.sqrt(P)))
                maps = sim.T.reshape(N, 1, h, h).float()
                maps = F.interpolate(maps, size=(H, W), mode="bilinear", align_corners=False)
                arg = maps.reshape(N, H * W).argmax(1).cpu().numpy()
                args[name] = [(int(a) % W, int(a) // W) for a in arg]
        for j, (eid, txt) in enumerate(phrases):
            bxs = boxes[eid]
            def hit(xy):
                x, y = xy
                return any(x1 <= x <= x2 and y1 <= y <= y2 for (x1, y1, x2, y2) in bxs)
            ptypes = etypes.get(eid, set())
            # category-unique: every type of this phrase has exactly ONE entity in the image
            uniq = all(len(type_entities.get(t, set())) == 1 for t in ptypes)
            pal_hit = hit(args["pal"][j])
            base_miss = {b: (not hit(args[b][j])) for b in ("sail", "fa", "mlp")}
            # primary target: PAL hit, SAIL+FA both miss, category-unique
            if pal_hit and uniq and (base_miss["sail"] or base_miss["fa"]):
                cx = sum((b[0]+b[2])/2 for b in bxs)/len(bxs); cy = sum((b[1]+b[3])/2 for b in bxs)/len(bxs)
                def dist(xy): return math.hypot(xy[0]-cx, xy[1]-cy)
                cands.append({
                    "image_id": image_id, "phrase": txt, "eid": eid, "types": sorted(ptypes),
                    "n_boxes": len(bxs), "img_wh": [W, H],
                    "pal_xy": args["pal"][j], "sail_xy": args["sail"][j], "fa_xy": args["fa"][j], "mlp_xy": args["mlp"][j],
                    "sail_miss": base_miss["sail"], "fa_miss": base_miss["fa"], "mlp_miss": base_miss["mlp"],
                    "sailfa_both_miss": base_miss["sail"] and base_miss["fa"],
                    "all3_miss": base_miss["sail"] and base_miss["fa"] and base_miss["mlp"],
                    "sail_dist": round(dist(args["sail"][j]), 1), "fa_dist": round(dist(args["fa"][j]), 1),
                    "mlp_dist": round(dist(args["mlp"][j]), 1),
                })
        if (i+1) % 200 == 0:
            logger.info(f"  {i+1}/{len(ids)} imgs, {len(cands)} cands")
    # rank: SAIL+FA both miss first, then by min(sail,fa) distance (both clearly off)
    cands.sort(key=lambda c: (c["sailfa_both_miss"], min(c["sail_dist"], c["fa_dist"])), reverse=True)
    json.dump(cands, open("scratch_eval/grounding_fig_candidates.json", "w"), indent=1)
    logger.info(f"=== {len(cands)} candidates -> scratch_eval/grounding_fig_candidates.json ===")
    print("\n=== TOP 30 (PAL hit, category-unique; target: SAIL+FA miss) ===")
    print(f"{'image_id':12} {'phrase':26} {'type':11} {'nb':>2} {'sail':>5} {'fa':>5} {'mlp':>5} {'sailD':>6} {'faD':>6}")
    for c in cands[:30]:
        mk=lambda b:"MISS" if b else "hit"
        print(f"{c['image_id']:12} {c['phrase'][:25]:26} {c['types'][0] if c['types'] else '?':11} {c['n_boxes']:>2} "
              f"{mk(c['sail_miss']):>5} {mk(c['fa_miss']):>5} {mk(c['mlp_miss']):>5} {c['sail_dist']:>6} {c['fa_dist']:>6}")

if __name__ == "__main__":
    main()
