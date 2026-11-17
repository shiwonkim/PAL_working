"""CSA cls/ret via CSATrainer.fit with eval datasets passed in (refactored src.train
does NOT load eval datasets, and CSA saves no state_dict checkpoint -> src.eval can't
load it). This reuses the repo's correct zero-shot + retrieval eval (incl. the R@1
unique-image dedup fix) by building eval loaders like src/eval.py and letting
CSATrainer.fit() do: CCA fit (pinned layer from config features.layer_img/txt) -> eval
-> save zero_shot_results*.csv + retrieval_results*.csv.

Usage: python csa_clsret.py --config_path <cfg> --label <name> [--seed N] [--subsample N]
Paper zs = stl10,cifar100,caltech101,dtd,eurosat ; rt = flickr30,coco_karpathy.
"""
import argparse, os, sys
from pathlib import Path
import yaml, torch
import torchvision.transforms as transforms
sys.path.insert(0, "/workspace/PAL")
from src.utils.yaml_loader import Loader, merge_dicts
from src.datasets.image_text_dataset import ImageTextDataset
from src.datasets.data_utils import get_datasets, get_default_transforms
from src.training.trainers.csa_trainer import CSATrainer
from torch.utils.data import DataLoader
from loguru import logger

ZS = ["stl10", "cifar100", "caltech101", "dtd", "eurosat"]
RT = ["flickr30", "coco_karpathy"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config_path", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subsample", type=int, default=0, help="0 = full (no subsample)")
    args = p.parse_args()

    with open(args.config_path) as f:
        cfg = yaml.load(f, Loader=Loader)
    cfg = merge_dicts(cfg.get("defaults", {}), cfg.get("overrides", {}))
    cfg["evaluation"]["zero_shot_datasets"] = ZS
    cfg["evaluation"]["retrieval_datasets"] = RT
    # deterministic seed for CCA subsample reproducibility
    import numpy as np, random
    np.random.seed(args.seed); random.seed(args.seed); torch.manual_seed(args.seed)
    cfg["training"]["random_state"] = args.seed
    sub = args.subsample if args.subsample > 0 else None
    if sub is not None:
        cfg["training"]["n_random_subsample_train"] = sub

    os.environ.setdefault("WANDB_MODE", "offline")
    import wandb
    wandb.init(project="csa_clsret", name=args.label, mode="offline", reinit=True)

    data_path = Path(cfg["paths"]["data_path"])
    pre = transforms.Compose([
        transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    _sel = cfg["features"].get("selection_path")
    _dk = {"selection_path": _sel} if _sel else {}
    if cfg["features"]["dataset"] == "coco2017":
        # coco2017 (110K) raw annotations/images are NOT local — only the cached
        # train features (+ their dataframe) were transferred. Build train/val
        # datasets straight from the cached dataframe so feature cache-hit works
        # without the annotation JSON. val = small slice (CSA never fits on val).
        class _CachedDF(torch.utils.data.Dataset):
            def __init__(self, df, name): self.df = df.reset_index(drop=True); self.name = name
            def __len__(self): return len(self.df)
            def __getitem__(self, i): raise RuntimeError("coco2017 cache-hit only")
        _tf = "results/features/sentence_transformers_all_roberta_large_v1-coco2017-train-avg.npy"
        _df = torch.load(_tf, weights_only=False, mmap=True)["dataframe"]
        train_ds = _CachedDF(_df, "coco2017")
        val_ds = _CachedDF(_df.iloc[:2000], "coco2017")
    else:
        train_ds, val_ds = get_datasets(dataset=cfg["features"]["dataset"], transform=pre, root_dir=data_path, **_dk)
    if cfg["features"]["dataset"] not in ("coco", "coco2017", "flickr30", "pathcap"):
        train_ds = ImageTextDataset(dataset=train_ds, label_templates=cfg["features"]["label_templates"],
            template_key=cfg["features"]["template_key"], precompute_captions=cfg["features"]["precompute_captions"])
        val_ds = ImageTextDataset(dataset=val_ds, label_templates=cfg["features"]["label_templates"],
            template_key=cfg["features"]["template_key"], precompute_captions=cfg["features"]["precompute_captions"])
        train_ds.name = cfg["features"]["dataset"]; val_ds.name = cfg["features"]["dataset"]
    mk = lambda ds: DataLoader(ds, batch_size=cfg["features"]["batch_size"], num_workers=cfg["features"]["num_workers"],
        shuffle=False, drop_last=False, pin_memory=True, collate_fn=ImageTextDataset.collate_fn)
    train_loader, val_loader = mk(train_ds), mk(val_ds)

    eval_zs = []
    for name in ZS:
        try:
            _, ds = get_datasets(dataset=name, transform=get_default_transforms(), root_dir=data_path)
            eval_zs.append((name, ds)); logger.info(f"  ZS loaded '{name}' size={len(ds)}")
        except Exception as e:
            logger.error(f"  ZS failed '{name}': {type(e).__name__}: {e}")
    eval_rt = []
    for name in RT:
        try:
            _rk = _dk if name == cfg["features"]["dataset"] else {}
            _, ds = get_datasets(dataset=name, transform=get_default_transforms(), root_dir=data_path, **_rk)
            eval_rt.append((name, ds)); logger.info(f"  RT loaded '{name}' size={len(ds)}")
        except Exception as e:
            logger.error(f"  RT failed '{name}': {type(e).__name__}: {e}")

    trainer = CSATrainer(config=cfg, train_dataset=train_loader, val_dataset=val_loader,
        eval_zero_shot_datasets=eval_zs, eval_retrieval_datasets=eval_rt, **cfg["alignment"])
    # Seed immediately before fit(): the trainer's subsample uses an unseeded
    # torch.randperm, and nothing between here and that call consumes torch RNG
    # (features load from cache). This makes the subsample depend on --seed.
    torch.manual_seed(args.seed)
    trainer.fit(n_random_subsample_train=sub)
    logger.info("=== CSA clsret DONE ===")

if __name__ == "__main__":
    main()
