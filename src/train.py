import os

# expandable_segments avoids CUDA memory-fragmentation OOMs for token-level
# baselines (e.g. FA/SAIL) at batch 4096: the allocator returns fragmented
# "reserved but unallocated" space to satisfy large contiguous requests instead
# of raising. It only changes how memory is allocated, not any computation, so
# results/loss are unaffected. Must be set before the CUDA caching allocator
# initialises (before torch touches the GPU), hence the top of the entry point.
# setdefault so an explicit PYTORCH_CUDA_ALLOC_CONF env override still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# wandb is an OPTIONAL mirror, not the result store (results live under
# results/<run_id>/). Default to offline so training needs no wandb login;
# an explicit WANDB_MODE (e.g. "online") still wins via setdefault.
os.environ.setdefault("WANDB_MODE", "offline")

import argparse
from pathlib import Path
from typing import List

import torchvision.transforms as transforms
import wandb
import yaml
from loguru import logger
from torch.utils.data import DataLoader

from src.datasets.image_text_dataset import ImageTextDataset
from src.datasets.audio_text_dataset import AudioTextDataset, WavCapsDataset
from src.utils.yaml_loader import Loader, merge_dicts
from src.datasets.data_utils import get_datasets, get_default_transforms
from src.training.trainers.alignment_trainer import AlignmentTrainer
from src.training.trainers.clip_eval_trainer import CLIPEvalTrainer
from src.training.trainers.csa_trainer import CSATrainer


def load_dataset(
    dataset_name: str,
    data_path: Path,
    batch_size: int = 16,
    num_workers: int = 1,
    label_templates: List[str] = ["a photo of a {label}"],
    template_key: str = "label",
    precompute_captions: bool = True,
    selection_path: str = None,
):
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    # selection_path (Quilt-1M filtered/subsampled selection) only applies to
    # datasets whose get_datasets branch accepts it; pass it only when set so
    # other branches' constructors aren't handed an unexpected kwarg.
    ds_kwargs = {"selection_path": selection_path} if selection_path else {}
    train_dataset, val_dataset = get_datasets(
        dataset=dataset_name,
        transform=transform,
        root_dir=data_path,
        **ds_kwargs,
    )

    # Caption datasets (real image-text pairs) feed the pipeline directly; only
    # classification datasets get wrapped with label templates below.
    if dataset_name not in ("coco", "coco2017", "flickr30", "pathcap"):
        train_dataset = ImageTextDataset(
            dataset=train_dataset,
            label_templates=label_templates,
            template_key=template_key,
            precompute_captions=precompute_captions,
        )
        val_dataset = ImageTextDataset(
            dataset=val_dataset,
            label_templates=label_templates,
            template_key=template_key,
            precompute_captions=precompute_captions,
        )
        train_dataset.name = dataset_name
        val_dataset.name = dataset_name

    # since we're purely using the train dataset
    # for obtaining the embeddings we don't need to shuffle
    train_dataset = DataLoader(
        train_dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
        collate_fn=ImageTextDataset.collate_fn,
    )
    val_dataset = DataLoader(
        val_dataset,
        batch_size=batch_size,
        drop_last=False,
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
        collate_fn=ImageTextDataset.collate_fn,
    )

    return train_dataset, val_dataset


def load_audio_dataset(config, batch_size: int = 16, num_workers: int = 0):
    """Stage 1 audio train/val loaders (WavCaps AudioSet_SL), when x_modality="audio".

    Mirrors ``load_dataset``'s "return two DataLoaders" contract but for the audio
    side. transform/tokenizer are left None here and installed later by the feature
    pipeline (FeatureStore sets the waveform transform for audio extraction and the
    tokenizer + loading_type for text extraction), exactly as the image path does.
    Only the training split is built here — eval (Clotho / AudioCaps test) is loaded
    separately by src/eval.py, same as the image path.

    The train/val split is the reproducible seeded holdout inside WavCapsDataset
    (fixed on the post-blacklist clip list before missing/0.0s drops).
    """
    a = config["features"]["audio"]
    common = dict(
        captions_json=a["captions_json"],
        audio_dir=a["audio_dir"],
        blacklists=a.get("blacklists", []),
        val_size=a.get("val_size", 2500),
        seed=a.get("seed", 42),
        expect_n=a.get("expect_n"),
    )
    train_ds = WavCapsDataset(split="train", **common)
    val_ds = WavCapsDataset(split="val", **common)
    # Stable cache-name for both splits (suffix carries train/val); avoids the
    # default type-name only if a caller wants to override.
    train_ds.name = val_ds.name = a.get("name", "WavCapsDataset")
    logger.info(
        f"audio train/val: {len(train_ds)} / {len(val_ds)} clips "
        f"(blacklist dropped {train_ds.n_dropped_blacklist}, "
        f"zero/missing train {train_ds.n_dropped_zero}/{train_ds.n_missing_audio})"
    )
    mk = lambda ds: DataLoader(
        ds, batch_size=batch_size, drop_last=False, shuffle=False,
        pin_memory=True, num_workers=num_workers,
        collate_fn=AudioTextDataset.collate_fn,
    )
    return mk(train_ds), mk(val_ds)


def load_unimodal_data(config, data_path):
    """Load additional single-modality datasets used only by structure_reg.

    ``unimodal_data`` in the config lists text-only and image-only datasets
    (unpaired); their features feed structure_reg's per-modality term, not the
    contrastive loss. Returns ``{"text": [...], "image": [...]}`` of
    ``(name, DataLoader)`` pairs, or ``None`` when ``unimodal_data.use`` is false.
    """
    if not config["training"]["unimodal_data"]["use"]:
        return None

    text_unimodal_data = []
    image_unimodal_data = []
    for modality in ["text", "image"]:
        if config["training"]["unimodal_data"][modality] is None:
            continue
        for dataset_name in config["training"]["unimodal_data"][modality]:
            orig_dataset_name = dataset_name
            use_val_set = False
            range_from = None
            range_to = None
            if "_val" in dataset_name:
                dataset_name = dataset_name.replace("_val", "")
                use_val_set = True
            if "_" in dataset_name:
                range_from = int(dataset_name.split("_")[1])
                range_to = int(dataset_name.split("_")[2])
                dataset_name = dataset_name.split("_")[0]
            try:
                ds_train, ds_val = get_datasets(
                    dataset=dataset_name,
                    transform=get_default_transforms(),
                    root_dir=data_path,
                )
                if use_val_set:
                    ds_train = ds_val
                if range_from is not None and range_to is not None:
                    ds_train.df = ds_train.df.iloc[range_from:range_to]
                    ds_train.df.reset_index(drop=True, inplace=True)
                if config["training"]["unimodal_data"].get("samples", None):
                    ds_train.df = ds_train.df.sample(
                        n=config["training"]["unimodal_data"]["samples"]
                    )
                    ds_train.df.reset_index(drop=True, inplace=True)
                train_loader = DataLoader(
                    ds_train,
                    batch_size=config["features"]["batch_size"],
                    drop_last=False,
                    shuffle=False,
                    pin_memory=True,
                    num_workers=config["features"]["num_workers"],
                )
                if modality == "text":
                    text_unimodal_data.append((orig_dataset_name, train_loader))
                else:
                    image_unimodal_data.append((orig_dataset_name, train_loader))
                logger.info(
                    f"Successfully loaded unimodal data '{orig_dataset_name}', "
                    f"train size: {len(ds_train)}"
                )
            except Exception as e:
                logger.error(f"Error on {dataset_name}: {e}")

    return {"text": text_unimodal_data, "image": image_unimodal_data}


def run(
    config_path,
    wandb_notes=None,
    seed=None,
):
    """Build the trainer from a config and train one alignment layer pair.

    Trains only (no evaluation): features are loaded from cache or extracted on
    a miss (FeatureStore extract-or-load), the alignment layers are trained, and
    a checkpoint is saved. Run ``src/eval.py`` afterwards to evaluate it.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise ValueError(f"Unable to find config yaml file: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=Loader)
    # merge defaults with overrides (overrides take precedence)
    config = merge_dicts(config.get("defaults", {}), config.get("overrides", {}))

    # Optional CLI seed override for multi-seed runs: when --seed is omitted
    # (seed=None) the config's random_state is used unchanged; when given it
    # overrides random_state (weight init, subsample selection, batch shuffle).
    if seed is not None:
        config["random_state"] = seed
        logger.info(f"Seed overridden from CLI: random_state={seed}")

    # Output contract: everything for this run lands under results/<run_id>/.
    # run_id (config stem + seed) is injected into the config so the trainer writes
    # its checkpoints there; we also add a train.log file sink and snapshot the
    # merged config so the run directory is self-describing.
    from src.utils import run_io
    save_path = config["paths"]["save_path"]
    run_id = run_io.derive_run_id(config_path, config["random_state"])
    config["run_id"] = run_id
    run_io.add_file_logger(save_path, run_id, "train")
    run_io.snapshot_config(save_path, run_id, config)
    logger.info(f"[output] run_id={run_id} -> {run_io.run_dir(save_path, run_id)}")

    data_path = Path(config["paths"]["data_path"])
    if config["features"].get("x_modality") == "audio":
        # Stage 1: the "image side" is audio (BEATs); build WavCaps train/val.
        train_dataset, val_dataset = load_audio_dataset(
            config=config,
            batch_size=config["features"]["batch_size"],
            num_workers=config["features"]["num_workers"],
        )
    else:
        train_dataset, val_dataset = load_dataset(
            dataset_name=config["features"]["dataset"],
            data_path=data_path,
            batch_size=config["features"]["batch_size"],
            num_workers=config["features"]["num_workers"],
            label_templates=config["features"]["label_templates"],
            template_key=config["features"]["template_key"],
            precompute_captions=config["features"]["precompute_captions"],
            selection_path=config["features"].get("selection_path"),
        )

    # Additional single-modality data for structure_reg only (None otherwise;
    # the contrastive loss uses the paired train_dataset above).
    additional_unimodal_data = load_unimodal_data(config, data_path)

    # Evaluation datasets are NOT loaded here: training only trains + checkpoints.
    # Retrieval / zero-shot evaluation is a separate stage (src/eval.py), which
    # loads the eval datasets itself. AlignmentTrainer's eval_*_datasets default
    # to None, so they are simply omitted.
    trainer_kwargs = {
        "config": config,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "wandb_notes": wandb_notes,
    }
    trainer_kwargs = trainer_kwargs | config["alignment"]
    if "cca" in config["training"].keys() and config["training"]["cca"]:
        trainer = CSATrainer(**trainer_kwargs)
    elif "clip" in config["training"].keys() and config["training"]["clip"]:
        trainer = CLIPEvalTrainer(**trainer_kwargs)
    else:
        trainer = AlignmentTrainer(**trainer_kwargs)
    trainer.fit(
        additional_unimodal_data=additional_unimodal_data,
        n_random_subsample_train=config["training"].get(
            "n_random_subsample_train"
        ),
        n_random_subsample_val=config["training"].get(
            "n_random_subsample_val"
        ),
    )
    del trainer


def build_arg_parser(description="Experiments for the Representation Alignment."):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the config yaml.",
    )
    parser.add_argument(
        "--wandb_notes",
        type=str,
        help="Notes for the wandb run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override config['random_state'] (weight init, subsample, shuffle). "
        "Omit to use the config value (default 42). Set per run for multi-seed.",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run(config_path=args.config_path, wandb_notes=args.wandb_notes, seed=args.seed)
