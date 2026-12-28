"""B6: add CSA + ASIF per-dataset rows to appendix_datascale_per_dataset.csv.
CSA: cls/ret (results/csa_ds_n{n}_seed{s}), seg/gr (csa_seggr json) — full 3-seed.
ASIF: cls/ret from clsret logs (seed44/123 only; seed42 per-dataset log lost),
      seg from ckpt-dir csv (seed42) + scratch csv (44/123) = 3-seed,
      gr from gasifds csvs = 3-seed.
mean/std computed over AVAILABLE seeds. gr val splits not produced for CSA/ASIF (test only).
"""
import csv, glob, json, re, os, statistics as st

SIZES = [1000, 2000, 5000, 10000, 20000, 50000]
SEEDS = [42, 44, 123]
ZS = ["stl10", "cifar100", "caltech101", "dtd", "eurosat"]
APP = "csv/appendix_datascale_per_dataset.csv"
rows = list(csv.DictReader(open(APP)))
FN = list(rows[0].keys())  # size,task,dataset,metric,method,seed42,seed44,seed123,mean,std

def seg_fg(path):
    r = list(csv.DictReader(open(path)))[0]
    v = [float(x) for k, x in r.items() if k not in ("method", "strategy", "background")]
    return round(100 * st.mean(v) if v and v[0] <= 1 else st.mean(v), 3)

def put(method, size, task, dataset, metric, perseed):
    """perseed: {seed:val}; write/overwrite a row."""
    row = next((r for r in rows if r["method"] == method and r["size"] == str(size)
                and r["task"] == task and r["dataset"] == dataset and r["metric"] == metric), None)
    if row is None:
        row = {k: "" for k in FN}
        row.update(size=str(size), task=task, dataset=dataset, metric=metric, method=method)
        rows.append(row)
    for s in SEEDS:
        if s in perseed and perseed[s] is not None:
            row[f"seed{s}"] = f"{perseed[s]}"
    nums = [perseed[s] for s in SEEDS if s in perseed and perseed[s] is not None]
    if len(nums) >= 2:
        prec = 4 if metric not in ("mIoU-fg",) else 3
        row["mean"] = f"{st.mean(nums):.{prec}f}"; row["std"] = f"{st.pstdev(nums):.{prec}f}"
    elif len(nums) == 1:
        row["mean"] = f"{nums[0]}"; row["std"] = ""

# ---------- CSA (full 3-seed) ----------
for n in SIZES:
    # cls/ret
    cls_ps = {ds: {} for ds in ZS}
    rt_ps = {(d, m): {} for d in ("flickr30", "coco_karpathy") for m in ("I2T-R@1", "T2I-R@1")}
    for s in SEEDS:
        zf = glob.glob(f"results/csa_ds_n{n}_seed{s}/zero_shot_results*.csv")
        rf = glob.glob(f"results/csa_ds_n{n}_seed{s}/retrieval_results*.csv")
        if zf:
            z = list(csv.DictReader(open(zf[0])))[0]
            for ds in ZS: cls_ps[ds][s] = round(float(z[f"{ds}/top1_acc_micro"]), 4)
        if rf:
            r = list(csv.DictReader(open(rf[0])))[0]
            for (d, m) in rt_ps: rt_ps[(d, m)][s] = round(float(r[f"{d}/{m}"]), 4)
    for ds in ZS: put("CSA", n, "zs", ds, "top1_acc_micro", cls_ps[ds])
    for (d, m) in rt_ps: put("CSA", n, "rt", d, m, rt_ps[(d, m)])
    # seg/gr from json
    seg_ps = {ds: {} for ds in ("voc2012", "pascal_context", "ade20k")}
    gr_ps = {k: {} for k in ("flickr30", "referit_test", "refcocog_test")}
    for s in SEEDS:
        jf = f"scratch_eval/csa_seggr_csa_ds_n{n}_seed{s}.json"
        if not os.path.exists(jf): continue
        d = json.load(open(jf))
        for ds in seg_ps:
            if ds in d.get("seg", {}): seg_ps[ds][s] = round(d["seg"][ds], 3)
        g = d.get("gr", {})
        if "flickr" in g: gr_ps["flickr30"][s] = g["flickr"]
        if "referit_test" in g: gr_ps["referit_test"][s] = g["referit_test"]
        if "refcocog_test" in g: gr_ps["refcocog_test"][s] = g["refcocog_test"]
    for ds in seg_ps: put("CSA", n, "seg", ds, "mIoU-fg", seg_ps[ds])
    for ds in gr_ps: put("CSA", n, "gr", ds, "pointing_acc", gr_ps[ds])

# ---------- ASIF ----------
zs_pat = re.compile(r"(Stl10|Cifar100|Caltech101|Dtd|Eurosat) - top1_acc_micro: ([0-9.]+)")
rt_pat = re.compile(r"(Flickr30|Coco_karpathy) - .*?I2T-R@1: ([0-9.]+).*?T2I-R@1: ([0-9.]+)")
ZSN = {"Stl10": "stl10", "Cifar100": "cifar100", "Caltech101": "caltech101", "Dtd": "dtd", "Eurosat": "eurosat"}
for n in SIZES:
    cls_ps = {ds: {} for ds in ZS}
    rt_ps = {(d, m): {} for d in ("flickr30", "coco_karpathy") for m in ("I2T-R@1", "T2I-R@1")}
    # seed42: from results/eval_eval_asif_pooled_k{n}/ CSVs (NOT a lost log — these exist)
    zf = glob.glob(f"results/eval_eval_asif_pooled_k{n}/zero_shot_results*.csv")
    rf = glob.glob(f"results/eval_eval_asif_pooled_k{n}/retrieval_results*.csv")
    if zf and rf:
        z = list(csv.DictReader(open(zf[0])))[0]; r = list(csv.DictReader(open(rf[0])))[0]
        for ds in ZS:
            if f"{ds}/top1_acc_micro" in z: cls_ps[ds][42] = round(float(z[f"{ds}/top1_acc_micro"]), 4)
        for d in ("flickr30", "coco_karpathy"):
            for met in ("I2T-R@1", "T2I-R@1"):
                for key in (f"{d}/{met}", f"{d.replace('coco_karpathy','coco')}/{met}"):
                    if key in r: rt_ps[(d, met)][42] = round(float(r[key]), 4); break
    for s in (44, 123):  # seed44/123 from 3-seed clsret logs
        lp = f"logs/asif_ds_3seed/clsret_asif_ds_n{n}_seed{s}.log"
        if not os.path.exists(lp): continue
        t = open(lp, errors="ignore").read()
        for m in zs_pat.finditer(t): cls_ps[ZSN[m.group(1)]][s] = round(float(m.group(2)), 4)
        for m in rt_pat.finditer(t):
            d = "flickr30" if m.group(1) == "Flickr30" else "coco_karpathy"
            rt_ps[(d, "I2T-R@1")][s] = round(float(m.group(2)), 4)
            rt_ps[(d, "T2I-R@1")][s] = round(float(m.group(3)), 4)
    for ds in ZS: put("ASIF", n, "zs", ds, "top1_acc_micro", cls_ps[ds])
    for (d, m) in rt_ps: put("ASIF", n, "rt", d, m, rt_ps[(d, m)])
    # seg: seed42 ckpt-dir + 44/123 scratch
    seg_ps = {ds: {} for ds in ("voc2012", "pascal_context", "ade20k")}
    for ds in seg_ps:
        p42 = glob.glob(f"results/alignment-*-asif_pooled_k{n}/*seed42/checkpoints/{ds}_seg_iou.csv")
        if p42: seg_ps[ds][42] = seg_fg(p42[0])
        for s in (44, 123):
            p = f"scratch_eval/seg_asif_ds_n{n}_seed{s}_{ds}.csv"
            if os.path.exists(p): seg_ps[ds][s] = seg_fg(p)
    for ds in seg_ps: put("ASIF", n, "seg", ds, "mIoU-fg", seg_ps[ds])
    # gr: 3-seed from gasifds
    gr_ps = {k: {} for k in ("flickr30", "referit_test", "refcocog_test")}
    for s in SEEDS:
        fp = f"scratch_eval/gasifds_flickr_asif_ds_n{n}_seed{s}.csv"
        if os.path.exists(fp): gr_ps["flickr30"][s] = round(float(list(csv.DictReader(open(fp)))[0]["pointing_acc"]), 4)
        for k, var in (("referit_test", "referit"), ("refcocog_test", "refcocog")):
            vp = f"scratch_eval/gasifds_{var}_asif_ds_n{n}_seed{s}.csv"
            if os.path.exists(vp):
                for r in csv.DictReader(open(vp)):
                    if r["split"] == "test": gr_ps[k][s] = round(float(r["pointing_acc"]), 4)
    for ds in gr_ps: put("ASIF", n, "gr", ds, "pointing_acc", gr_ps[ds])

with open(APP, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FN); w.writeheader(); w.writerows(rows)

# ---- report ----
def cov(method):
    import collections
    c = collections.Counter()
    for r in rows:
        if r["method"] == method and (r["seed42"] or r["seed44"] or r["seed123"]):
            c[r["task"]] += 1
    return dict(c)
print("CSA per-dataset rows:", cov("CSA"))
print("ASIF per-dataset rows:", cov("ASIF"))
print("expected per method: zs=30(5ds*6sz) rt=24 seg=18 gr=18")
