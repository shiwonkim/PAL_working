"""Build encoder-diversity per-dataset appendix: 6 combos x 6 methods x (5 zs + 4 rt + 3 seg + 3 gr).
Single-seed. Robust multi-convention path resolvers (cls/ret eval dirs, seg ckpt/scratch, gr ged/json).
Reports coverage + genuinely-missing cells. Output: csv_final/appendix/from_figure6_encoder_diversity_per_dataset.csv
"""
import csv, glob, json, re, os, statistics as st

COMBOS = [  # (lab, text_model_disp, vision_disp, roberta_stem_for_ckpt, lvm_stem, combo_tag_for_evaleval)
    ("vitl_roberta", "RoBERTa-large", "DINOv2 ViT-L"),
    ("vitl_qwen25", "Qwen2.5-0.5B", "DINOv2 ViT-L"),
    ("vitl_gteqwen2", "gte-Qwen2-1.5B", "DINOv2 ViT-L"),
    ("vitl_mpnet", "all-mpnet-base-v2", "DINOv2 ViT-L"),
    ("vitb_roberta", "RoBERTa-large", "DINOv2 ViT-B"),
    ("vitb_mpnet", "all-mpnet-base-v2", "DINOv2 ViT-B"),
]
METHODS = ["pal", "fa", "sail", "mlp", "csa", "asif"]
CFG = {"pal": "token_k512", "fa": "fa_d512", "sail": "sail_star_concat", "mlp": "mlp_d512_struct"}
ZS = ["stl10", "cifar100", "caltech101", "dtd", "eurosat"]
SEGDS = ["voc2012", "pascal_context", "ade20k"]

# cls/ret eval dir candidates per (combo, method)
def clsret_dirs(combo, m):
    cands = []
    if m in ("csa",):
        cands = [f"results/csa_ed_{combo}"]
    elif m in ("asif",):
        cands = [f"results/eval_asif_ed_{combo}"]
    elif m in ("fa", "sail", "mlp", "pal"):
        cfg = CFG[m]
        if combo == "vitl_roberta":
            mm = {"pal": "pal", "fa": "fa", "sail": "sail", "mlp": "mlp"}[m]
            cands = [f"results/eval_roberta_{mm}_seed42"]
        elif combo == "vitl_qwen25":
            mm = {"pal": "pal", "fa": "fa", "sail": "sail", "mlp": "mlp"}[m]
            cands = [f"results/eval_qwen25_{mm}_seed42"]
        elif combo == "vitl_gteqwen2":
            mm = {"pal": "pal", "fa": "fa", "sail": "sail", "mlp": "mlp"}[m]
            cands = [f"results/eval_gteqwen2_{mm}_seed42"]
        elif combo in ("vitl_mpnet", "vitb_roberta"):
            cands = [f"results/eval_eval_{combo}_{cfg}"]
        elif combo == "vitb_mpnet":
            cands = [f"results/eval_vitbmpnet_{m}"]
    return cands

def read_clsret(combo, m):
    for d in clsret_dirs(combo, m):
        zf = glob.glob(f"{d}/zero_shot_results*.csv"); rf = glob.glob(f"{d}/retrieval_results*.csv")
        if zf and rf:
            z = list(csv.DictReader(open(zf[0])))[0]; r = list(csv.DictReader(open(rf[0])))[0]
            cls = {ds: round(float(z[f"{ds}/top1_acc_micro"]), 4) for ds in ZS if f"{ds}/top1_acc_micro" in z}
            rt = {}
            for d2 in ("flickr30", "coco_karpathy", "coco"):
                for met in ("I2T-R@1", "T2I-R@1"):
                    k = f"{d2}/{met}"
                    if k in r: rt[("coco_karpathy" if d2 == "coco" else d2, met)] = round(float(r[k]), 4)
            return cls, rt
    return {}, {}

def seg_fg(path):
    r = list(csv.DictReader(open(path)))[0]
    v = [float(x) for k, x in r.items() if k not in ("method", "strategy", "background")]
    return round(100 * st.mean(v) if v and v[0] <= 1 else st.mean(v), 3)

SEGCSV_COMBO = {"vitl_roberta": "roberta", "vitl_qwen25": "qwen25", "vitl_gteqwen2": "gteqwen2"}
def read_seg(combo, m):
    out = {}
    if m == "csa":
        jf = f"scratch_eval/csa_seggr_csa_ed_{combo}.json"
        if os.path.exists(jf):
            d = json.load(open(jf)).get("seg", {})
            for ds in SEGDS:
                if ds in d: out[ds] = round(d[ds], 3)
        return out
    cfg = CFG.get(m, "")
    for ds in SEGDS:
        pats = []
        if m == "asif":
            pats += [f"scratch_eval/seg_ed_asif_ed_{combo}_{ds}.csv",
                     f"scratch_eval/seg_asif_ed_{combo}_{ds}.csv"]
        elif combo in SEGCSV_COMBO:  # vitl roberta/qwen25/gteqwen2 -> results/seg_csv
            pats += [f"results/seg_csv/seg_{ds}_{SEGCSV_COMBO[combo]}_{m}_seed42.csv"]
        elif combo == "vitb_mpnet":
            pats += [f"scratch_eval/seg_ed_vitbmpnet_{m}_{ds}.csv"]
        elif combo in ("vitl_mpnet", "vitb_roberta"):  # ckpt-dir
            pats += glob.glob(f"results/alignment-*-{combo}_{cfg}_seed42/*/checkpoints/{ds}_seg_iou.csv")
        for p in pats:
            if os.path.exists(p): out[ds] = seg_fg(p); break
    return out

def read_gr(combo, m):
    # returns {flickr30:v, referit_test:v, refcocog_test:v}
    out = {}
    if m == "csa":
        jf = f"scratch_eval/csa_seggr_csa_ed_{combo}.json"
        if os.path.exists(jf):
            g = json.load(open(jf)).get("gr", {})
            if "flickr" in g: out["flickr30"] = g["flickr"]
            for k in ("referit_test", "refcocog_test"):
                if k in g: out[k] = g[k]
        return out
    # label patterns
    labs = []
    if m == "asif": labs = [f"asif_ed_{combo}"]
    elif combo == "vitb_mpnet": labs = [f"vitbmpnet_{m}"]
    else: labs = [f"encdivgr_{combo}_{m}"]
    for lab in labs:
        fp = f"scratch_eval/ged_flickr_{lab}.csv"
        if os.path.exists(fp):
            # take LAST row: these CSVs are appended (overnight wrong-layer run first,
            # layer-fix run last) -> last = corrected per-combo layers.
            rowsf = list(csv.DictReader(open(fp)))
            out["flickr30"] = round(float(rowsf[-1]["pointing_acc"]), 4)
        for k, var in (("referit_test", "referit"), ("refcocog_test", "refcocog")):
            vp = f"scratch_eval/ged_{var}_{lab}.csv"
            if os.path.exists(vp):
                for r in csv.DictReader(open(vp)):
                    if r["split"] == "test": out[k] = round(float(r["pointing_acc"]), 4)
    return out

rows = []
miss = {"clsret": [], "seg": [], "gr": []}
for combo, tm, vm in COMBOS:
    for m in METHODS:
        cls, rt = read_clsret(combo, m)
        if not cls: miss["clsret"].append(f"{combo}/{m}")
        for ds in ZS:
            if ds in cls: rows.append(dict(combo=combo, text_model=tm, vision_model=vm, method=m, task="zs", dataset=ds, metric="top1_acc_micro", value=cls[ds]))
        for (d2, met), v in rt.items():
            rows.append(dict(combo=combo, text_model=tm, vision_model=vm, method=m, task="rt", dataset=d2, metric=met, value=v))
        seg = read_seg(combo, m)
        if len(seg) < 3: miss["seg"].append(f"{combo}/{m}({len(seg)}/3)")
        for ds in SEGDS:
            if ds in seg: rows.append(dict(combo=combo, text_model=tm, vision_model=vm, method=m, task="seg", dataset=ds, metric="mIoU-fg", value=seg[ds]))
        gr = read_gr(combo, m)
        if len(gr) < 3: miss["gr"].append(f"{combo}/{m}({len(gr)}/3)")
        for ds, v in gr.items():
            rows.append(dict(combo=combo, text_model=tm, vision_model=vm, method=m, task="gr", dataset=ds, metric="pointing_acc", value=v))

fn = ["combo", "text_model", "vision_model", "method", "task", "dataset", "metric", "value"]
with open("csv_final/appendix/from_figure6_encoder_diversity_per_dataset.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rows)
print(f"rows: {len(rows)}  -> csv_final/appendix/from_figure6_encoder_diversity_per_dataset.csv")
print("clsret missing:", miss["clsret"] or "NONE")
print("seg incomplete:", miss["seg"] or "NONE")
print("gr incomplete:", miss["gr"] or "NONE")
