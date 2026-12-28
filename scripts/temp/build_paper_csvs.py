"""Compile PAL-paper + Rebuttal result numbers into per-table CSVs under csv/.

Schema (mirrors results/final/): key columns + seed42, seed44, seed123, mean, std.
Single-seed experiments leave seed44/seed123/mean/std blank (placeholders for the
planned 3-seed runs). Values come from results/final/*.csv or eval logs — NOT the
PDF; each table is then verified against the PDF-printed value (mismatches flagged;
single-seed and seg=direct values are expected to differ from the current PDF).

Local numbers-check tooling (uncommitted). Pathology is sourced elsewhere (skip).
"""
from __future__ import annotations

import csv as _csv
from pathlib import Path

OUT = Path("csv")
FINAL = Path("results/final")

# per-method 3-seed final CSVs (task,dataset,metric,seed42,seed44,seed123,mean,std)
FINAL_3SEED = {
    "linear_rs": "linear_d512_struct", "mlp_rs": "mlp_d512_struct",
    "sail": "sail_star_concat", "fa": "fa_d512", "pal": "pal_token_k512",
}
SEED_COLS = ["seed42", "seed44", "seed123", "mean", "std"]


def _read_final(name):
    """{(task,dataset,metric): {seed42,seed44,seed123,mean,std}} from a 3-seed CSV."""
    d = {}
    for r in _csv.DictReader(open(FINAL / f"{name}_final_metrics.csv")):
        d[(r["task"], r["dataset"], r["metric"])] = {k: r[k] for k in SEED_COLS}
    return d


def _read_wide_singleseed(path):
    """First data row of a wide eval CSV (col -> value) for a single-seed method."""
    rows = list(_csv.DictReader(open(path)))
    return rows[0] if rows else {}


def _blank_others(seed42):
    return {"seed42": seed42, "seed44": "", "seed123": "", "mean": "", "std": ""}


# ---- Table 2: zero-shot classification + cross-modal retrieval ----
T2_ZS = ["stl10", "cifar100", "caltech101", "dtd", "eurosat"]
T2_RT = [("flickr30", "I2T-R@1"), ("flickr30", "T2I-R@1"),
         ("coco_karpathy", "I2T-R@1"), ("coco_karpathy", "T2I-R@1")]
# PDF Table 2 (fractions) for verification — [stl10,cifar100,caltech101,dtd,eurosat,
#   flkI2T,flkT2I,cocoI2T,cocoT2I]
T2_PDF = {
    "csa": [.756, .360, .259, .123, .173, .440, .325, .251, .192],
    "linear_rs": [.926, .461, .557, .159, .292, .624, .479, .405, .294],
    "mlp_rs": [.928, .466, .569, .162, .260, .614, .477, .403, .294],
    "sail": [.888, .458, .570, .134, .274, .519, .410, .386, .292],
    "fa": [.934, .459, .562, .165, .304, .630, .489, .435, .328],
    "pal": [.953, .488, .609, .177, .346, .763, .618, .563, .426],
}
T2_ORDER = ["csa", "linear_rs", "mlp_rs", "sail", "fa", "pal"]


def _csa_table2():
    """CSA single-seed rows from results/csa_full wide eval CSVs."""
    zs = _read_wide_singleseed("results/csa_full/zero_shot_results_5000_mutual_knnrice_True.csv")
    rt = _read_wide_singleseed("results/csa_full/retrieval_results_5000_mutual_knnrice_True.csv")
    out = {}
    for ds in T2_ZS:
        v = zs.get(f"{ds}/top1_acc_micro", "")
        out[("zs", ds, "top1_acc_micro")] = _blank_others(round(float(v), 4) if v else "")
    for ds, met in T2_RT:
        for key in (f"{ds}/{met}", f"{'coco' if ds=='coco_karpathy' else ds}/{met}"):
            if key in rt:
                out[("rt", ds, met)] = _blank_others(round(float(rt[key]), 4)); break
        else:
            out[("rt", ds, met)] = _blank_others("")
    return out


def build_table2():
    src = {"csa": _csa_table2()}
    for m, name in FINAL_3SEED.items():
        src[m] = _read_final(name)

    keys = [("zs", ds, "top1_acc_micro") for ds in T2_ZS] + [("rt", ds, met) for ds, met in T2_RT]
    rows, mism = [], []
    for mi, m in enumerate(T2_ORDER):
        for ki, (task, ds, met) in enumerate(keys):
            vals = src[m].get((task, ds, met), _blank_others(""))
            rows.append({"method": m, "task": task, "dataset": ds, "metric": met, **vals})
            # verify seed42 vs PDF
            s42 = vals["seed42"]
            if s42 != "":
                pdf = T2_PDF[m][ki]
                if abs(float(s42) - pdf) > 0.003:
                    mism.append(f"{m}/{ds}/{met}: ours(seed42)={s42} PDF={pdf}")

    OUT.mkdir(exist_ok=True)
    with open(OUT / "paper_table2_zs_retrieval.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["method", "task", "dataset", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/paper_table2_zs_retrieval.csv ({len(rows)} rows)")
    print("PDF verification (seed42 vs printed Table 2):")
    if mism:
        for x in mism:
            print("  MISMATCH " + x)
    else:
        print("  all seed42 values match PDF within 0.003")


if __name__ == "__main__":
    import sys
    {"table2": build_table2}.get(sys.argv[1] if len(sys.argv) > 1 else "table2", build_table2)()


# ---- Table 3: zero-shot segmentation (DIRECT decoding; single-seed) ----
def build_table3_seg():
    src = list(_csv.DictReader(open(FINAL / "seg_direct_vs_paper_factorized.csv")))
    rows = []
    for r in src:
        m = r["method"]; ds = r["dataset"]
        for metric, col in (("mIoU-fg", "miou_fg_direct"), ("mIoU-all", "miou_all_direct")):
            rows.append({"method": m, "dataset": ds, "metric": metric,
                         **_blank_others(r[col])})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "paper_table3_seg.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["method", "dataset", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/paper_table3_seg.csv ({len(rows)} rows) — DIRECT decoding (differs from PDF factorized by design)")


# ---- Rebuttal 9q1o Q2: Flickr30k pointing-game (single-seed; our exact reproduction) ----
GROUND_PDF = {"linear": .377, "mlp": .387, "sail": .558, "fa": .606, "pal": .690}
def build_grounding():
    src = {r["method"] if False else r["label"]: r
           for r in _csv.DictReader(open(FINAL / "grounding_flickr30k_pointing_repro.csv"))}
    rows, mism = [], []
    for m in ["linear", "mlp", "sail", "fa", "pal"]:
        v = src.get(m, {}).get("pointing_acc", "")
        rows.append({"method": m, "metric": "pointing_acc", **_blank_others(v)})
        if v and abs(float(v) - GROUND_PDF[m]) > 0.003:
            mism.append(f"{m}: ours={v} PDF={GROUND_PDF[m]}")
    with open(OUT / "rebuttal_grounding.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["method", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/rebuttal_grounding.csv ({len(rows)} rows)")
    print("  PDF verify:", "all match" if not mism else "MISMATCH " + "; ".join(mism))


# ---- Rebuttal 9q1o Q4 / 2Mov W1W3: data-scale sweep (Avg cls/ret/seg; single-seed) ----
def build_datascale():
    rows = []
    for r in _csv.DictReader(filter(lambda l: not l.startswith("#"),
                                    open(FINAL / "datasize_task_avg_vitl_roberta.csv"))):
        for metric in ("cls", "ret", "seg"):
            rows.append({"size": r["size"], "method": r["method"], "metric": metric,
                         **_blank_others(r[metric])})
    with open(OUT / "rebuttal_datascale_500_110k.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["size", "method", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/rebuttal_datascale_500_110k.csv ({len(rows)} rows)")


# ---- Rebuttal 9q1o Q3: encoder-diversity (Avg cls/ret/seg per encoder pair; single-seed) ----
def build_encoder_diversity():
    rows = []
    for r in _csv.DictReader(filter(lambda l: not l.startswith("#"),
                                    open(FINAL / "encoder_diversity_task_avg.csv"))):
        for metric in ("cls", "ret", "seg"):
            rows.append({"text_model": r["text_model"], "vision_model": r["vision_model"],
                         "method": r["method"], "metric": metric, **_blank_others(r[metric])})
    with open(OUT / "rebuttal_encoder_diversity.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["text_model", "vision_model", "method", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/rebuttal_encoder_diversity.csv ({len(rows)} rows)")


# ---- Avg aggregation over datasets (cls/ret/seg), matching rebuttal tables ----
_CLS_DS = ["stl10", "cifar100", "caltech101", "dtd", "eurosat"]
_RET = [("flickr30", "I2T-R@1"), ("flickr30", "T2I-R@1"),
        ("coco_karpathy", "I2T-R@1"), ("coco_karpathy", "T2I-R@1")]
_SEG_DS = ["voc2012", "pascal_context", "ade20k"]


def _agg_from_cap(cap, col):
    def avg(keys):
        vals = [float(cap[k][col]) for k in keys if k in cap and cap[k].get(col) not in (None, "")]
        return round(sum(vals) / len(vals), 4) if vals else ""
    return {
        "cls": avg([("zs", d, "top1_acc_micro") for d in _CLS_DS]),
        "ret": avg([("rt", d, m) for d, m in _RET]),
        "seg": avg([("seg", d, "mIoU-fg") for d in _SEG_DS]),
    }


def _read_cap():
    cap = {}
    for r in _csv.DictReader(open(FINAL / "cap_pooling_ablation_final_metrics.csv")):
        cap[(r["task"], r["dataset"], r["metric"])] = {"mean": r["mean"], "MAP": r["MAP"], "CAP": r["CAP"]}
    return cap


def _write_avg_table(fname, variant_rows, keycol="variant"):
    rows = []
    for name, agg in variant_rows:
        for metric in ("cls", "ret", "seg"):
            rows.append({keycol: name, "metric": metric, **_blank_others(agg.get(metric, ""))})
    with open(OUT / fname, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=[keycol, "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/{fname} ({len(rows)} rows)")


def build_table5_token_cap():
    cap = _read_cap()
    _write_avg_table("paper_table5_token_cap.csv", [
        ("global_only", {}),                        # source: cls_k512 (not aggregated here) -> placeholder
        ("full_tokens_mean", _agg_from_cap(cap, "mean")),
        ("full_tokens_CAP", _agg_from_cap(cap, "CAP")),
    ])
    print("  NOTE: global_only row is placeholder (source cls_k512 — assemble separately)")


def build_pooling():
    cap = _read_cap()
    _write_avg_table("rebuttal_pooling.csv", [
        ("PAL_mean", _agg_from_cap(cap, "mean")),
        ("MHA", _agg_from_cap(cap, "MAP")),          # MAP (manual-SDPA attn) ≈ learned-query MHA
        ("PAL_max", {}),                             # source: token_k512_max eval -> placeholder
        ("PAL_ASP", _agg_from_cap(cap, "CAP")),
    ])
    print("  NOTE: PAL_max row is placeholder (source token_k512_max eval); MHA sourced from MAP column")


# ---- Rebuttal W1: fixed(ASIF) vs learnable, global/token (Avg cls/ret; seg placeholder) ----
def build_fixed_vs_learnable():
    src = {r["method"]: r for r in _csv.DictReader(open(FINAL / "fixed_vs_learnable_anchors.csv"))}
    ZS = ["stl10", "cifar100", "caltech", "dtd", "eurosat"]
    RT = ["flk I2T", "flk T2I", "coco I2T", "coco T2I"]
    def agg(row):
        cls = round(sum(float(row[c]) for c in ZS) / len(ZS), 4)
        ret = round(sum(float(row[c]) for c in RT) / len(RT), 4)
        return {"cls": cls, "ret": ret, "seg": ""}   # seg not in this CSV -> placeholder
    variants = [
        ("fixed_global (ASIF)", agg(src["fixed_pooled K=512"])),
        ("fixed_token", agg(src["fixed_cap K=512"])),
        ("learnable_global", {}),                      # cls_k512 -> placeholder
        ("learnable_token (PAL)", agg(src["PAL learnable-512"])),
    ]
    _write_avg_table("rebuttal_fixed_vs_learnable.csv", variants)
    print("  NOTE: seg columns + learnable_global are placeholders (source not in this CSV)")


# ---- shells for source-missing tables (structure ready; fill when numbers arrive) ----
def build_shells():
    cap = _read_cap()
    pal_full = _agg_from_cap(cap, "CAP")            # PAL main = token_k512 = tau0.03 = K512

    # Table 6: data scale 80K/110K  (80K from datascale 'full'; 110K placeholder)
    ds = {r["method"]: r for r in _csv.DictReader(filter(lambda l: not l.startswith("#"),
          open(FINAL / "datasize_task_avg_vitl_roberta.csv"))) if r["size"] == "full"}
    rows = []
    for size in ("80K", "110K"):
        for m in ("PAL", "linear", "mlp", "fa", "sail"):
            for metric in ("cls", "ret", "seg"):
                v = ds.get(m, {}).get(metric, "") if size == "80K" else ""
                rows.append({"size": size, "method": m, "metric": metric, **_blank_others(v)})
    with open(OUT / "paper_table6_datascale.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["size", "method", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/paper_table6_datascale.csv (80K filled, 110K shell)")

    # Table 7: pooling tau sweep  (0.03 = PAL main; others shell)
    rows = []
    for tau in ("0.02", "0.03", "0.05", "0.07", "0.1"):
        for metric in ("cls", "ret", "seg"):
            v = pal_full[metric] if tau == "0.03" else ""
            rows.append({"tau": tau, "metric": metric, **_blank_others(v)})
    with open(OUT / "paper_table7_tau.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["tau", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print("wrote csv/paper_table7_tau.csv (tau=0.03 filled, rest shell — SOURCE MISSING)")

    # Fig 4: K sweep  (K=512 = PAL main; others shell — SOURCE on another server)
    rows = []
    for K in ("32", "64", "128", "256", "512"):
        for metric in ("cls", "ret", "seg"):
            v = pal_full[metric] if K == "512" else ""
            rows.append({"K": K, "metric": metric, **_blank_others(v)})
    with open(OUT / "paper_fig4_ksweep.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["K", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print("wrote csv/paper_fig4_ksweep.csv (K=512 filled, rest shell — SOURCE another server)")


# ---- Rebuttal projector (PAL vs PAL+Proj); Rebuttal W5 CLIP; Fig1; Table1 ----
def build_projector():
    cap = _read_cap()
    pal = _agg_from_cap(cap, "CAP")
    zs = _read_wide_singleseed("results/eval_proj512_seed42/zero_shot_results_5000_mutual_knnrice_True.csv")
    rt = _read_wide_singleseed("results/eval_proj512_seed42/retrieval_results_5000_mutual_knnrice_True.csv")
    pp_cls = round(sum(float(zs[f"{d}/top1_acc_micro"]) for d in _CLS_DS) / 5, 4)
    pp_ret = round(sum(float(rt[f"{d}/{m}"]) for d, m in _RET) / 4, 4)
    _write_avg_table("rebuttal_projector.csv", [
        ("PAL", pal),
        ("PAL_proj", {"cls": pp_cls, "ret": pp_ret, "seg": ""}),
    ])
    print("  NOTE: PAL_proj seg + train loss-gaps are placeholders")


def build_clip():
    # CLIP-L/14 reference from scripts/vlm_baselines/RESULTS_natural_UNIFIED.md (our vlm eval).
    clip = {"stl10": .994, "cifar100": .783, "caltech101": .932, "dtd": .554, "eurosat": .634,
            ("flickr30", "I2T-R@1"): .874, ("flickr30", "T2I-R@1"): .679,
            ("coco_karpathy", "I2T-R@1"): .563, ("coco_karpathy", "T2I-R@1"): .365,
            "VOC20": 29.1, "Context": 23.5, "ADE20K": 13.8}
    rows = []
    for d in _CLS_DS:
        rows.append({"method": "clip", "task": "zs", "dataset": d, "metric": "top1_acc_micro", **_blank_others(clip[d])})
    for d, m in _RET:
        rows.append({"method": "clip", "task": "rt", "dataset": d, "metric": m, **_blank_others(clip[(d, m)])})
    for d in ("VOC20", "Context", "ADE20K"):
        rows.append({"method": "clip", "task": "seg", "dataset": d, "metric": "mIoU-fg", **_blank_others(clip[d])})
    with open(OUT / "rebuttal_clip.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["method", "task", "dataset", "metric"] + SEED_COLS)
        w.writeheader(); w.writerows(rows)
    print(f"wrote csv/rebuttal_clip.csv ({len(rows)} rows) — CLIP reference; pair with PAL rows from table2/3")


def build_table1():
    # structural metadata (projector / token-level / trainable params) — from PDF Table 1 / configs
    data = [("csa", "no", "no", ""), ("linear_rs", "yes", "no", "1.0M"),
            ("mlp_rs", "yes", "no", "1.3M"), ("sail", "yes", "no", "96.5M"),
            ("fa", "yes", "yes", "4.5M"), ("pal", "no", "yes", "1.0M")]
    with open(OUT / "paper_table1_baselines.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["method", "projector", "token_level", "trainable_params"])
        w.writerows(data)
    print("wrote csv/paper_table1_baselines.csv (descriptive)")
