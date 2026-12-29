"""Standalone re-eval: load a trained checkpoint and run zero-shot
classification + retrieval on a different dataset list. Used to extend
the comparison table with DTD, Flowers102, GTSRB, Flickr30k after
training has finished.

Usage:
    python -m src.eval --config_path configs/... \
        --ckpt path/to/checkpoint-epochN.pth \
        --label run_label_for_log \
        [--zs dtd,flowers,gtsrb] \
        [--rt flickr30]
"""
import argparse
import os
import re
from pathlib import Path

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as _F
import yaml
from loguru import logger
from torch.utils.data import DataLoader

# keep ToTensor robust (legacy fix, now handled in source but harmless here)
_orig_to_tensor = _F.to_tensor


def _safe_to_tensor(pic):
    if isinstance(pic, torch.Tensor):
        return pic
    return _orig_to_tensor(pic)


_F.to_tensor = _safe_to_tensor

from src.datasets.image_text_dataset import ImageTextDataset  # noqa: E402
from src.utils.yaml_loader import Loader, merge_dicts  # noqa: E402
from src.datasets.data_utils import (  # noqa: E402
    get_datasets,
    get_default_transforms,
)
from src.training.trainers.alignment_trainer import AlignmentTrainer  # noqa: E402
from src.utils.checkpoint import load_alignment_layer  # noqa: E402
from src.utils import run_io  # noqa: E402
from src.datasets.audio_text_dataset import (  # noqa: E402
    AudioTextDataset,
    ClothoDataset,
    WavCapsDataset,
)
from src.train import load_audio_dataset  # noqa: E402

# Audio retrieval eval sets. Clotho v2.1 (Zenodo 4783391) ships three splits; the
# evaluation split (1,045 clips x 5 captions = 5,225 rows) is the one the
# audio-text retrieval literature reports. Keyed by the --rt name.
AUDIO_RT_SPLITS = {
    "clotho_eval": "evaluation",
    "clotho_val": "validation",
    "clotho_dev": "development",
}

# WavCaps held-out split as an IN-DOMAIN retrieval set, the audio analogue of the
# paper's COCO Karpathy test (§V-A: "Flickr30k and the COCO Karpathy test split
# (in-domain held-out)"). Clotho is the out-of-domain/zero-shot side. Identical
# split recipe to training (seeded holdout fixed on the post-blacklist list), so
# these 2,500 clips were never trained on. Note 1 caption/clip here vs 5 for
# Clotho, which makes T2A's gallery dedup a no-op on this set.
AUDIO_RT_WAVCAPS = {"wavcaps_val": "val"}


def build_audio_retrieval_datasets(names, cfg, data_path):
    """(name, ClothoDataset) pairs for the audio path; mirrors the image branch.

    ``.name`` is set so FeatureStore's cache key is the split, not the class name --
    otherwise all three Clotho splits would collide on one ``ClothoDataset-eval-*``
    cache. transform/tokenizer stay None: the feature pipeline installs the waveform
    transform (audio pass) and the tokenizer + TXT_ONLY loading_type (text pass).
    """
    root = cfg["features"].get("audio", {}).get(
        "clotho_root", str(Path(data_path) / "clotho")
    )
    acfg = cfg["features"].get("audio", {})
    out = []
    for name in names:
        try:
            if name in AUDIO_RT_WAVCAPS:
                ds = WavCapsDataset(
                    captions_json=acfg["captions_json"],
                    audio_dir=acfg["audio_dir"],
                    blacklists=acfg.get("blacklists", []),
                    split=AUDIO_RT_WAVCAPS[name],
                    val_size=acfg.get("val_size", 2500),
                    seed=acfg.get("seed", 42),
                    expect_n=acfg.get("expect_n"),
                )
            elif name in AUDIO_RT_SPLITS:
                ds = ClothoDataset(root=root, split=AUDIO_RT_SPLITS[name])
            else:
                logger.error(
                    f"  RT unknown audio dataset '{name}' (known: "
                    f"{sorted(AUDIO_RT_SPLITS) + sorted(AUDIO_RT_WAVCAPS)})"
                )
                continue
            ds.name = name
            n_clip = ds.df["audio_path"].nunique()
            logger.info(f"  RT loaded '{name}' rows={len(ds)} clips={n_clip} "
                        f"(captions/clip={len(ds) / max(n_clip, 1):.2f})")
            out.append((name, ds))
        except Exception as e:
            logger.error(f"  RT failed '{name}': {type(e).__name__}: {e}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", required=True, help="Run label for log output")
    p.add_argument("--zs", default="", help="Comma-separated zero-shot datasets")
    p.add_argument("--rt", default="", help="Comma-separated retrieval datasets")
    p.add_argument("--img_layer", type=int, default=None,
                   help="Image layer index (auto-detected from ckpt path if omitted)")
    p.add_argument("--txt_layer", type=int, default=None,
                   help="Text layer index (auto-detected from ckpt path if omitted)")
    p.add_argument("--txt_ckpt", default=None,
                   help="Optional: load alignment_text from a DIFFERENT checkpoint than "
                        "--ckpt (image layer still from --ckpt). Used to measure "
                        "image<->text forgetting: --ckpt bl_raw --txt_ckpt 3.3c swaps in "
                        "the cov-trained text anchors (A_T) over bl_raw's image anchors "
                        "(A_I0); omit for the baseline (A_I0,A_T0). Both text layers are "
                        "Qwen layer 23, so --txt_layer is unchanged.")
    p.add_argument("--token_level_zs", type=str, default=None,
                   choices=["true", "false"],
                   help="Override token_level_zero_shot (default: use config)")
    p.add_argument("--use_synonyms", type=str, default=None,
                   choices=["true", "false"],
                   help="Override evaluation.use_synonyms (per-class synonym ensembling)")
    args = p.parse_args()

    # Layer indices: prefer the legacy "(23, 24)" pattern in the ckpt path (old
    # checkpoints), then fall back to the config below (canonical run-dir
    # checkpoints no longer embed the layer pair in their path).
    if args.img_layer is None or args.txt_layer is None:
        m = re.search(r'\((\d+),\s*(\d+)\)', args.ckpt)
        if m:
            if args.img_layer is None:
                args.img_layer = int(m.group(1))
            if args.txt_layer is None:
                args.txt_layer = int(m.group(2))
            logger.info(f"Auto-detected layers from ckpt path: img={args.img_layer}, txt={args.txt_layer}")

    cfg_path = Path(args.config_path)
    with open(cfg_path) as f:
        cfg = yaml.load(f, Loader=Loader)
    cfg = merge_dicts(cfg.get("defaults", {}), cfg.get("overrides", {}))

    # Config fallback for layer indices (source of truth for canonical runs).
    if args.img_layer is None:
        args.img_layer = cfg["features"].get("layer_img")
    if args.txt_layer is None:
        args.txt_layer = cfg["features"].get("layer_txt")
    if args.img_layer is None or args.txt_layer is None:
        raise ValueError(
            "Layer indices unknown: pass --img_layer/--txt_layer, or set "
            "features.layer_img / features.layer_txt in the config."
        )

    zs_list = [x.strip() for x in args.zs.split(",") if x.strip()]
    rt_list = [x.strip() for x in args.rt.split(",") if x.strip()]
    cfg["evaluation"]["zero_shot_datasets"] = zs_list
    cfg["evaluation"]["retrieval_datasets"] = rt_list

    if args.token_level_zs is not None:
        override = args.token_level_zs == "true"
        cfg["evaluation"]["token_level_zero_shot"] = override
        cfg["training"]["token_level"] = override

    if args.use_synonyms is not None:
        cfg["evaluation"]["use_synonyms"] = args.use_synonyms == "true"

    # Output contract: results/<run_id>/eval/ — run_id from the config + the
    # checkpoint's seed (so eval lands next to the run that produced the ckpt).
    _m = re.search(r"_seed(\d+)", str(args.ckpt))
    seed = int(_m.group(1)) if _m else cfg.get("random_state", 42)
    save_path = cfg["paths"]["save_path"]
    run_id = run_io.derive_run_id(args.config_path, seed)
    method = cfg["training"].get("alignment_layer_name") or (
        "CSA" if cfg["training"].get("cca") else ""
    )
    run_io.add_file_logger(save_path, run_id, "eval")
    run_io.snapshot_config(save_path, run_id, cfg)
    _eval_dir = run_io.eval_dir(save_path, run_id)
    logger.info(f"[output] run_id={run_id} -> {_eval_dir}")

    # Disable wandb via env (we still need a real offline run because
    # base_trainer reads wandb.run.dir at __init__ time)
    os.environ.setdefault("WANDB_MODE", "offline")
    import wandb

    wandb.init(
        project="eval",
        name=f"eval_{args.label}",
        mode="offline",
        reinit=True,
    )

    data_path = Path(cfg["paths"]["data_path"])
    pre_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    # Minimal train/val loaders needed by the AlignmentTrainer constructor —
    # we never actually train, but the base class reads these. Use the same
    # COCO paths the trained run used (keeps features cache path consistent).
    _is_audio = cfg["features"].get("x_modality") == "audio"
    _sel = cfg["features"].get("selection_path")
    _ds_kwargs = {"selection_path": _sel} if _sel else {}
    if _is_audio:
        # Audio: these loaders are never used for eval, but AlignmentTrainer's base
        # class reads len() on them at construction. Reuse the TRAINING builder so
        # the WavCaps split (and its expect_n assert) is identical to the run that
        # produced the checkpoint, instead of loading an unrelated image dataset.
        train_loader, val_loader = load_audio_dataset(
            config=cfg,
            batch_size=cfg["features"]["batch_size"],
            num_workers=cfg["features"]["num_workers"],
        )
    else:
        train_ds, val_ds = get_datasets(
            dataset=cfg["features"]["dataset"],
            transform=pre_transform,
            root_dir=data_path,
            **_ds_kwargs,
        )
        if cfg["features"]["dataset"] not in (
            "coco", "coco2017", "flickr30", "pathcap"
        ):
            train_ds = ImageTextDataset(
                dataset=train_ds,
                label_templates=cfg["features"]["label_templates"],
                template_key=cfg["features"]["template_key"],
                precompute_captions=cfg["features"]["precompute_captions"],
            )
            val_ds = ImageTextDataset(
                dataset=val_ds,
                label_templates=cfg["features"]["label_templates"],
                template_key=cfg["features"]["template_key"],
                precompute_captions=cfg["features"]["precompute_captions"],
            )
            train_ds.name = cfg["features"]["dataset"]
            val_ds.name = cfg["features"]["dataset"]
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg["features"]["batch_size"],
            num_workers=cfg["features"]["num_workers"],
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            collate_fn=ImageTextDataset.collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg["features"]["batch_size"],
            num_workers=cfg["features"]["num_workers"],
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            collate_fn=ImageTextDataset.collate_fn,
        )

    # Build eval dataset list
    eval_zs = []
    for name in zs_list:
        try:
            _, ds = get_datasets(
                dataset=name, transform=get_default_transforms(), root_dir=data_path
            )
            eval_zs.append((name, ds))
            logger.info(f"  ZS loaded '{name}' size={len(ds)}")
        except Exception as e:
            logger.error(f"  ZS failed '{name}': {type(e).__name__}: {e}")

    if _is_audio:
        eval_rt = build_audio_retrieval_datasets(rt_list, cfg, data_path)
    else:
        eval_rt = []
        for name in rt_list:
            try:
                # In-domain retrieval on the training dataset uses its (val)
                # selection so the retrieval set matches the filtered train
                # distribution.
                _rt_kwargs = _ds_kwargs if name == cfg["features"]["dataset"] else {}
                _, ds = get_datasets(
                    dataset=name, transform=get_default_transforms(),
                    root_dir=data_path, **_rt_kwargs,
                )
                eval_rt.append((name, ds))
                logger.info(f"  RT loaded '{name}' size={len(ds)}")
            except Exception as e:
                logger.error(f"  RT failed '{name}': {type(e).__name__}: {e}")

    trainer = AlignmentTrainer(
        config=cfg,
        train_dataset=train_loader,
        val_dataset=val_loader,
        eval_zero_shot_datasets=eval_zs,
        eval_retrieval_datasets=eval_rt,
        **cfg["alignment"],
    )
    trainer.wandb_logging = False

    # Load checkpoint (handles both new state_dict format and legacy modules)
    ckpt = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    alignment_image = load_alignment_layer(
        ckpt["alignment_image"], "image", trainer.device
    )
    alignment_text = load_alignment_layer(
        ckpt["alignment_text"], "text", trainer.device
    )

    # Optional: override the text anchor layer from a separate checkpoint (image
    # stays from --ckpt). This is the image<->text "forgetting" probe -- same
    # retrieval, just A_T0 (bl_raw) swapped for A_T (e.g. 3.3c cov-trained). The
    # two must share the text layer index/shape (both Qwen-23, 512x896).
    if args.txt_ckpt:
        txt_ckpt = torch.load(args.txt_ckpt, weights_only=False, map_location="cpu")
        alignment_text = load_alignment_layer(
            txt_ckpt["alignment_text"], "text", trainer.device
        )
        logger.info(
            f"  text anchors OVERRIDDEN from --txt_ckpt={args.txt_ckpt} "
            f"(epoch={txt_ckpt.get('epoch')}); image anchors from --ckpt"
        )

    layer_img = args.img_layer
    layer_txt = args.txt_layer
    layer_comb_str = f"img_{layer_img}_txt_{layer_txt}"

    logger.info(f"=== RERUN EVAL  label={args.label}  ckpt={args.ckpt} ===")
    logger.info(
        f"  ckpt epoch={ckpt.get('epoch')} best_epoch={ckpt.get('best_epoch')} "
        f"alignment_layer={cfg['training']['alignment_layer_name']}"
    )

    with torch.no_grad():
        if eval_zs:
            zs_result = trainer.evaluate_zero_shot_classification(
                epoch=0,
                train_step=0,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                alignment_layer_combination=(layer_img, layer_txt),
                alignment_layer_combination_str=layer_comb_str,
                additional_result_dict={},
            )
            rows = run_io.rows_from_scores(run_id, seed, "zero_shot", zs_result or {}, method=method)
            run_io.write_eval_csv(_eval_dir / "zero_shot.csv", rows)
            for ds, cm in trainer.eval_confusions.items():
                run_io.write_confusion(_eval_dir / "confusion" / f"{ds}.csv", cm)
            logger.info(
                f"[output] wrote eval/zero_shot.csv ({len(rows)} rows) + "
                f"{len(trainer.eval_confusions)} confusion matrices"
            )
        if eval_rt:
            rt_result = trainer.evaluate_retrieval(
                epoch=0,
                train_step=0,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                alignment_layer_combination=(layer_img, layer_txt),
                alignment_layer_combination_str=layer_comb_str,
                additional_result_dict={},
            )
            rows = run_io.rows_from_scores(run_id, seed, "retrieval", rt_result or {}, method=method)
            run_io.write_eval_csv(_eval_dir / "retrieval.csv", rows)
            logger.info(f"[output] wrote eval/retrieval.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
