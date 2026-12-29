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

    # Auto-detect layer indices from checkpoint path, e.g. "(23, 24)_0.2903"
    if args.img_layer is None or args.txt_layer is None:
        m = re.search(r'\((\d+),\s*(\d+)\)', args.ckpt)
        if m:
            if args.img_layer is None:
                args.img_layer = int(m.group(1))
            if args.txt_layer is None:
                args.txt_layer = int(m.group(2))
            logger.info(f"Auto-detected layers from ckpt path: img={args.img_layer}, txt={args.txt_layer}")
        else:
            raise ValueError(
                "Cannot auto-detect layer indices from checkpoint path. "
                "Please specify --img_layer and --txt_layer explicitly."
            )

    cfg_path = Path(args.config_path)
    with open(cfg_path) as f:
        cfg = yaml.load(f, Loader=Loader)
    cfg = merge_dicts(cfg.get("defaults", {}), cfg.get("overrides", {}))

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
    _sel = cfg["features"].get("selection_path")
    _ds_kwargs = {"selection_path": _sel} if _sel else {}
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

    eval_rt = []
    for name in rt_list:
        try:
            # In-domain retrieval on the training dataset uses its (val) selection
            # so the retrieval set matches the filtered train distribution.
            _rt_kwargs = _ds_kwargs if name == cfg["features"]["dataset"] else {}
            _, ds = get_datasets(
                dataset=name, transform=get_default_transforms(), root_dir=data_path,
                **_rt_kwargs,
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
            trainer.evaluate_zero_shot_classification(
                epoch=0,
                train_step=0,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                alignment_layer_combination=(layer_img, layer_txt),
                alignment_layer_combination_str=layer_comb_str,
                additional_result_dict={},
            )
        if eval_rt:
            trainer.evaluate_retrieval(
                epoch=0,
                train_step=0,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                alignment_layer_combination=(layer_img, layer_txt),
                alignment_layer_combination_str=layer_comb_str,
                additional_result_dict={},
            )


if __name__ == "__main__":
    main()
