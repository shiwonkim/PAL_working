"""CSA seg + grounding via direct CCA refit (no state_dict ckpt exists for CSA).
Generalizes the old single-seed csa_overnight.py to any combo + subsample/seed.

Fits NormalizedCCA on train img[:,LI,:] + txt[:,LT,:] pooled features (optionally
subsampled with `seed`), wraps it as CSAMethod, then:
  seg: run_eval on voc2012 / pascal_context / ade20k  -> miou_fg (%)
  gr : flickr pointing + referit(test) + refcocog(test) -> pointing_acc; gr_avg = mean of the 3.
Saves results JSON. Combo params (feature stems, layers, dims) derived from --config_path.

Usage: python csa_seggr.py --config_path <cfg> --label <name> --tasks seg,gr [--seed N] [--subsample N]
"""
import argparse, json, traceback, numpy as np, torch
from pathlib import Path
from src.evaluation.zero_shot_segmentation import (
    build_vision_encoder, build_language_encoder, build_dataset, run_eval, load_config)
from src.evaluation.zero_shot_classifier import build_zero_shot_classifier
from src.evaluation.grounding import evaluate_pointing, load_ids_from_txt, load_test_ids
from src.evaluation.grounding_refcoco import load_items, evaluate_pointing_refcoco
from src.models.alignment.csa import NormalizedCCA
from loguru import logger

FEAT = "results/features/"
DEV = torch.device("cuda:0")

def stem(model_name):  # matches FeatureStore cache sanitization (observed)
    return model_name.replace("/", "_").replace("-", "_")

class CSAMethod:
    name = "csa"
    def __init__(self, cca, dum_txt, dum_img):
        self.cca = cca; self.DT = dum_txt; self.DI = dum_img
    def get_patch_features(self, layer_feats, device, n_prefix=1):
        p = layer_feats[n_prefix:, :].detach().cpu().numpy().astype(np.float32)
        proj, _ = self.cca.transform_data(p, np.repeat(self.DT, p.shape[0], 0))
        return torch.tensor(proj, device=device).float()
    def get_text_features(self, classnames, templates, tokenizer, language_model, layer_txt, device):
        clf = build_zero_shot_classifier(language_model=language_model, tokenizer=tokenizer,
            classnames=classnames, templates=templates, dataset=None, layer_index=layer_txt,
            alignment_layer=None, num_classes_per_batch=8, device=device, pool_txt=POOL,
            save_path=None, token_level=False)
        c = clf.float().cpu().numpy()
        _, proj = self.cca.transform_data(np.repeat(self.DI, c.shape[0], 0), c)
        return torch.tensor(proj, device=device).float()

def main():
    global POOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--tasks", default="seg,gr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--gr-variants", default="flickr,referit,refcocog,vg")
    args = ap.parse_args()
    tasks = set(args.tasks.split(","))
    GRV = set(args.gr_variants.split(","))
    out = args.out or f"scratch_eval/csa_seggr_{args.label}.json"
    RES = {"label": args.label, "seg": {}, "gr": {}}
    def save(): json.dump(RES, open(out, "w"), indent=1)

    cfg = load_config(args.config_path)
    LI = cfg["features"]["layer_img"]; LT = cfg["features"]["layer_txt"]
    POOL = cfg["features"].get("pool_txt", "avg")
    sim_dim = cfg["training"]["cca_kwargs"]["sim_dim"]
    img_model = cfg["alignment"]["lvm_model_name"]; txt_model = cfg["alignment"]["llm_model_name"]
    img_stem, txt_stem = stem(img_model), stem(txt_model)
    logger.info(f"[{args.label}] LI/LT={LI}/{LT} pool={POOL} sim_dim={sim_dim} img={img_stem} txt={txt_stem}")

    vm, tr, isz = build_vision_encoder(cfg, DEV)
    lm, tok = build_language_encoder(cfg, DEV)

    # ---- fit CCA on train pooled features (subsample by seed if requested) ----
    # 110K uses the full COCO2017 cache (d_name="coco2017"); datascale uses karpathy coco.
    _ds = "coco2017" if cfg["features"].get("dataset") == "coco2017" else "CocoCaptionDataset"
    img_all = torch.load(FEAT + f"{img_stem}-{_ds}-train-cls-r{isz}.npy", map_location="cpu", weights_only=False)
    txt_all = torch.load(FEAT + f"{txt_stem}-{_ds}-train-{POOL}.npy", map_location="cpu", weights_only=False)
    uniq = img_all["dataframe"].drop_duplicates(subset="image_path").index.to_numpy()
    IMG = img_all["features"][uniq][:, LI, :].float().numpy()
    TXT = txt_all["features"][uniq][:, LT, :].float().numpy()
    Ntot = IMG.shape[0]
    if args.subsample and args.subsample < Ntot:
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(Ntot, generator=g)[:args.subsample].numpy()
        IMG, TXT = IMG[idx], TXT[idx]
    logger.info(f"  fit CCA on img={IMG.shape} txt={TXT.shape}")
    sd = min(sim_dim, IMG.shape[0] - 1, IMG.shape[1], TXT.shape[1])
    cca = NormalizedCCA(sim_dim=sd, equal_weights=False, use_reg=False)
    cca.fit_transform_train_data(IMG, TXT)
    dum_txt = np.zeros((1, TXT.shape[1]), dtype=np.float32)
    dum_img = np.zeros((1, IMG.shape[1]), dtype=np.float32)
    method = CSAMethod(cca, dum_txt, dum_img)

    # ---- SEG ----
    if "seg" in tasks:
        for name, root in [("voc2012", "data/pascal_voc"), ("pascal_context", "data/pascal_context"), ("ade20k", "data/ade20k")]:
            try:
                ds, spec = build_dataset(name, root, False)
                r = run_eval(method, "ensemble", ds, spec, vm, tr, isz, tok, lm, LI, LT, DEV)
                RES["seg"][name] = round(r["miou_fg"] * 100, 3)
                logger.info(f"  SEG {name}: fg={r['miou_fg']*100:.2f}"); save()
            except Exception:
                logger.error(f"  SEG {name} ERROR:\n{traceback.format_exc()}")

    # ---- GR ----
    if "gr" in tasks:
        # flickr
        if "flickr" in GRV:
          try:
            sf = Path("data/flickr30k/test.txt")
            ids = load_ids_from_txt(sf) if sf.exists() else load_test_ids(Path("data/COCO/karpathy_splits/dataset_flickr30k.json"))
            r = evaluate_pointing(method, vm, tr, tok, lm, LI, LT, "data/flickr30k",
                                  "data/flickr30k_entities", ids, DEV, text_strategy="raw")
            RES["gr"]["flickr"] = round(r["pointing_acc"], 4)
            logger.info(f"  GR flickr: {r['pointing_acc']:.4f} ({r['hits']}/{r['total']})"); save()
          except Exception:
            logger.error(f"  GR flickr ERROR:\n{traceback.format_exc()}")
        # referit / refcocog / vg (test split)
        for variant, anndir, imgroot in [("referit", "data/referit", "data/referit/images"),
                                         ("refcocog", "data/refcoco", "data/COCO/train2014"),
                                         ("vg", "data/visual_genome", "data/visual_genome/images")]:
            if variant not in GRV: continue
            try:
                ann = Path(anndir) / f"{variant}_test.jsonl"
                items = load_items(ann)
                r = evaluate_pointing_refcoco(method, vm, tr, tok, lm, LI, LT, imgroot, items, DEV, text_strategy="raw")
                RES["gr"][f"{variant}_test"] = round(r["pointing_acc"], 4)
                logger.info(f"  GR {variant}/test: {r['pointing_acc']:.4f} ({r['hits']}/{r['total']})"); save()
            except Exception:
                logger.error(f"  GR {variant} ERROR:\n{traceback.format_exc()}")
        vals = [RES["gr"].get(k) for k in ("flickr", "referit_test", "refcocog_test")]
        if all(v is not None for v in vals):
            RES["gr"]["avg"] = round(sum(vals) / 3, 4)
            logger.info(f"  GR avg = {RES['gr']['avg']:.4f}")
    save(); logger.info("=== CSA seggr DONE ===")

if __name__ == "__main__":
    main()
