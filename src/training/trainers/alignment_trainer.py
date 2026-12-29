import ast
import copy
import gc
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torchmetrics
import wandb
from loguru import logger
from torch.utils.data import DataLoader
from torchinfo import summary
from tqdm import tqdm, trange

from src.models.alignment.alignment_factory import AlignmentFactory
from src.utils.checkpoint import load_alignment_layer, serialize_alignment_layer
from src.features.feature_spec import FeatureSpec
from src.features.feature_store import FeatureStore
from src.training.optim.optimizer import get_optimizer_type
from src.utils.plotting import embedding_plot, embedding_plot_w_markers
from src.utils.train_utils import EarlyStopping, clip_gradients, save_checkpoint
from src.datasets.data_utils import (
    FeatureDataset,
    get_meta_dict,
)
from src.evaluation.zero_shot_metadata import (
    DATASETS_TO_CLASSES,
    DATASETS_TO_SYNONYMS,
    DATASETS_TO_TEMPLATES,
    SIMPLE_PROMPT_TEMPLATE,
)
from src.evaluation.retrieval import (
    retrieval_metrics_df,
    text_to_image_retrieval_metrics,
)
from src.evaluation.zero_shot_classifier import (
    build_zero_shot_classifier,
    chunked_logits,
)
from src.training.loss.clip_loss import CLIPLoss
from src.training.loss.siglip_loss import SigLipLoss
from src.utils.measure_alignment import compute_score
from src.training.trainers.base_trainer import Trainer
from src.utils.utils import (
    continuity,
    safe_normalize,
    set_transform_dataset,
    trustworthiness,
)


@dataclass
class PreparedFeatures:
    """Output of ``AlignmentTrainer.prepare_features`` (fit phases A+B+C).

    Output of ``prepare_features``: the fully prepared feature tensors for ONE
    (image-layer, text-layer) pair — already layer-sliced (CLS) or token-loaded,
    deduped, subsampled, and augmented. ``_train_layer_pair`` consumes this to
    build and train the alignment layers; it adds nothing of its own.

    The train/val tensors are the (N, D) CLS slices in CLS mode or the
    (N, T, D) token tensors in token mode; ``text_mask_*`` is non-None only in
    token mode. ``image_features_*`` etc. are never None for a real run (a layer
    pair always yields features); Optional only documents intermediate states.
    """

    layer_comb: tuple
    layer_comb_score: float
    layer_comb_str: str
    image_features_train: Optional[torch.Tensor]
    text_features_train: Optional[torch.Tensor]
    image_features_val: Optional[torch.Tensor]
    text_features_val: Optional[torch.Tensor]
    text_mask_train: Optional[torch.Tensor]
    text_mask_val: Optional[torch.Tensor]
    additional_image_features: Optional[torch.Tensor]
    additional_text_features: Optional[torch.Tensor]
    # Image-side padding mask (True=valid). None for image (ViT: all tokens valid);
    # set only when the image side is audio (BEATs, short clips zero-padded).
    image_mask_train: Optional[torch.Tensor] = None
    image_mask_val: Optional[torch.Tensor] = None


class AlignmentTrainer(Trainer):
    def __init__(
        self,
        config: dict,
        train_dataset: DataLoader,
        val_dataset: DataLoader,
        llm_model_name: str,
        lvm_model_name: str,
        eval_zero_shot_datasets: Optional[List[DataLoader]] = None,
        eval_retrieval_datasets: Optional[List[DataLoader]] = None,
        cache_features: bool = False,
        print_model_summary: bool = True,
        wandb_logging: bool = True,
        wandb_project_name: str = "representation-alignment",
        wandb_notes: Optional[str] = None,
    ):
        self.exp_name = f"alignment-{AlignmentTrainer.get_model_name(llm_model_name)}-{AlignmentTrainer.get_model_name(lvm_model_name)}"
        config["llm_model_name"] = llm_model_name
        config["lvm_model_name"] = lvm_model_name
        config["experiment_name"] = self.exp_name
        super().__init__(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            config=config,
            experiment_name=self.exp_name,
            wandb_logging=wandb_logging,
            wandb_project_name=wandb_project_name,
            wandb_notes=wandb_notes,
        )
        self.cache_features = cache_features
        self.print_model_summary = print_model_summary
        # CLS (2D) vs token (3D/CAP) mode — config flag, read once and reused.
        self.token_level = bool(self.config["training"].get("token_level", False))

        self.save_path = Path(config["paths"]["save_path"])
        # Canonical run directory is results/<run_id>/ (run_id injected by
        # train.py / eval.py). When absent, fall back to the legacy
        # wandb.run.name + "(img, txt)_score_seed" layout.
        self.run_id = config.get("run_id")
        self.llm_model_name = llm_model_name
        self.lvm_model_name = lvm_model_name
        # Stage 1: the "image side" of the alignment can be audio (BEATs). Opt-in via
        # features.x_modality="audio"; default "image" leaves the image–text path
        # untouched. The audio encoder checkpoint/cache name comes from aud_model_name.
        self.x_modality = self.config["features"].get("x_modality", "image")
        self.aud_model_name = self.config["features"].get("aud_model_name", lvm_model_name)
        self.eval_zero_shot_datasets = eval_zero_shot_datasets
        self.eval_retrieval_datasets = eval_retrieval_datasets

        # cache dummies
        self.image_features_val = None
        self.image_features_train = None
        self.text_features_val = None
        self.text_features_train = None

        # the dataframe we use to store the scores
        self.df_scores_zero_shot = None
        self.df_scores_retrieval = None
        # raw confusion matrices from the last zero-shot eval, {dataset: np.ndarray};
        # consumed by src/eval.py to write results/<run_id>/eval/confusion/<dataset>.csv
        # (per-class IoU/acc/F1/balanced-acc are all recoverable from these).
        self.eval_confusions = {}

        # make sure that our experiment folder is there
        (self.save_path / self.exp_name).mkdir(parents=True, exist_ok=True)
        (self.save_path / (self.run_id or wandb.run.name)).mkdir(parents=True, exist_ok=True)

    def __del__(self):
        # do garbage collection
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def get_model_name(m_name: str):
        return FeatureStore.model_name(m_name)

    @staticmethod
    def get_feature_save_path(
        m_name: str, d_name: str, save_path: Path, suffix: str = ""
    ):
        return FeatureStore.cache_path(m_name, d_name, save_path, suffix)

    @property
    def feature_store(self) -> FeatureStore:
        """Lazy FeatureStore over the trainer's save_path/device/config.

        ``config`` is shared by reference so in-place pool/layer overrides made
        during fit() remain visible to the store.
        """
        fs = getattr(self, "_feature_store", None)
        if fs is None:
            fs = FeatureStore(self.save_path, self.device, self.config)
            self._feature_store = fs
        return fs

    def add_exp_suffix_to_name(self, base_name: str):
        save_name = f"{base_name}"
        save_name += f"_{self.config['layer_selection']['n_samples']}"
        save_name += f"_{self.config['layer_selection']['metric']}"
        if self.config["layer_selection"].get("metric_kwargs", None) is not None:
            save_name += "_".join(
                map(str, self.config["layer_selection"]["metric_kwargs"].values())
            )
        return save_name

    def get_llm(self, llm_model_name: str):
        return self.feature_store.get_llm(llm_model_name)

    def get_lvm(self, lvm_model_name: str):
        return self.feature_store.get_lvm(lvm_model_name)

    def get_text_features(
        self,
        loader,
        llm_model_name: str,
        suffix: str = "",
        dataset_name: Optional[str] = None,
        pool: Optional[str] = None,
        layer_index: Optional[int] = None,
    ):
        return self.feature_store.get_text_features(
            loader, llm_model_name, suffix=suffix, dataset_name=dataset_name,
            pool=pool, layer_index=layer_index,
        )

    def get_image_features(
        self,
        loader,
        lvm_model_name: str,
        suffix: str = "",
        dataset_name: Optional[str] = None,
        allow_image_dedup: bool = True,
        pool: Optional[str] = None,
        layer_index: Optional[int] = None,
    ):
        return self.feature_store.get_image_features(
            loader,
            lvm_model_name,
            suffix=suffix,
            dataset_name=dataset_name,
            allow_image_dedup=allow_image_dedup,
            pool=pool,
            layer_index=layer_index,
        )

    def compute_layer_alignment(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ):
        # compute similarity between the models on training set
        logger.debug("Computing alignment between modalities")
        alignment_csv = (
            self.save_path
            / self.exp_name
            / (self.add_exp_suffix_to_name("df_alignment") + ".csv")
        )
        # only read from memory when we're not subsampling!
        if (
            alignment_csv.exists()
            and self.n_random_subsample_train is None
            and self.n_random_subsample_val is None
        ):
            df_alignment = pd.read_csv(alignment_csv)
            df_alignment["indices"] = df_alignment["indices"].apply(ast.literal_eval)
            logger.debug('Loaded "df_alignment" from disk.')
        else:
            if self.config["layer_selection"]["type"] == "random":
                n_sel = min(
                    self.config["layer_selection"]["n_samples"],
                    image_features.shape[0],
                )
                # Opt-in reproducible sampling: with a seed the chosen rows (hence
                # the mutual-kNN layer pick) are deterministic across machines —
                # needed for the two-server Stage-1 pin. Absent a seed this falls
                # back to the legacy global-RNG behavior (main runs unchanged).
                _sel_seed = self.config["layer_selection"].get("seed")
                if _sel_seed is not None:
                    sel_samples = np.random.default_rng(_sel_seed).choice(
                        image_features.shape[0], n_sel, replace=False
                    )
                else:
                    sel_samples = np.random.choice(
                        image_features.shape[0], n_sel, replace=False
                    )
            else:
                raise ValueError(
                    f"Unknown layer selection type: {self.config['layer_selection']['type']}"
                )
            _, _, alignment_list = compute_score(
                x_feats=image_features[sel_samples].float().to(self.device),
                y_feats=text_features[sel_samples].float().to(self.device),
                metric=self.config["layer_selection"]["metric"],
                **self.config["layer_selection"].get("metric_kwargs", {}),
            )
            df_alignment = pd.DataFrame(alignment_list)
            df_alignment["indices_x"] = df_alignment["indices"].apply(lambda x: x[0])
            df_alignment["indices_y"] = df_alignment["indices"].apply(lambda x: x[1])
            # remove all scores from the concatenated layers, since we're not interested in them!
            df_alignment = df_alignment[
                (df_alignment["indices_x"] != -1) & (df_alignment["indices_y"] != -1)
            ]
            df_alignment.to_csv(alignment_csv, index=False)

        n_score_bins = self.config["layer_selection"]["n_score_bins"]
        sampled_csv = (
            self.save_path
            / self.exp_name
            / (
                self.add_exp_suffix_to_name("sampled_df_alignment")
                + f"_bins{n_score_bins}"
                + ".csv"
            )
        )
        if (
            sampled_csv.exists()
            and self.n_random_subsample_train is None
            and self.n_random_subsample_val is None
        ):
            sampled_df_alignment = pd.read_csv(sampled_csv)
            sampled_df_alignment["indices"] = sampled_df_alignment["indices"].apply(
                ast.literal_eval
            )
            logger.debug('Loaded "sampled_df_alignment" from disk.')
        else:
            df_alignment["quantile_bin"] = pd.qcut(
                df_alignment["alignment_score"],
                q=self.config["layer_selection"]["n_score_bins"],
                labels=False,
                duplicates="drop",
            )
            sampled_df_alignment = (
                df_alignment.groupby("quantile_bin", group_keys=False)
                .apply(
                    lambda x: x.sample(n=1, random_state=self.config["random_state"])
                )
                .reset_index(drop=True)
            )
            sampled_df_alignment = sampled_df_alignment.sort_values(
                by="alignment_score",
                ascending=False,
            )
            # make sure that the min and max is sampled
            df_alignment = df_alignment.sort_values(
                by="alignment_score",
                ascending=False,
            )
            series_highest = df_alignment.iloc[0]
            series_lowest = df_alignment.iloc[-1]
            sampled_df_alignment.iloc[0] = series_highest
            sampled_df_alignment.iloc[-1] = series_lowest
            # make sure that we are always as well including the last layers as well
            df_alignment = df_alignment.sort_values(
                by=["indices_x", "indices_y"],
                ascending=False,
            )
            last_layer = df_alignment.iloc[0].copy()
            last_layer["indices"] = (-1, -1)
            last_layer["indices_x"] = -1
            last_layer["indices_y"] = -1
            sampled_df_alignment.loc[len(sampled_df_alignment)] = last_layer
            # make sure we drop the duplicates, if any
            sampled_df_alignment.drop_duplicates(subset="indices", inplace=True)
            sampled_df_alignment.to_csv(sampled_csv, index=False)

        if self.config["layer_selection"]["best_only"]:
            logger.debug("Selecting only best layer to align")
            sampled_df_alignment = sampled_df_alignment.sort_values(
                by="alignment_score",
                ascending=False,
            )
            sampled_df_alignment = sampled_df_alignment.iloc[:1]
        elif self.config["layer_selection"]["last_only"]:
            logger.debug("Selecting only last layer to align")
            sampled_df_alignment = sampled_df_alignment[
                sampled_df_alignment["indices"] == (-1, -1)
            ]
        elif self.config["layer_selection"]["n_last_layers"] is not None:
            n_last_layers = self.config["layer_selection"]["n_last_layers"]
            df_alignment = df_alignment.sort_values(
                by=["indices_x", "indices_y"],
                ascending=False,
            )
            last_layer = df_alignment.iloc[0].copy()
            last_layer_index_x = last_layer["indices_x"]
            last_layer_index_y = last_layer["indices_y"]
            sel_layers_x = list(
                range(last_layer_index_x - n_last_layers + 1, last_layer_index_x + 1)
            )
            sel_layers_y = list(
                range(last_layer_index_y - n_last_layers + 1, last_layer_index_y + 1)
            )
            sampled_df_alignment = df_alignment[
                (df_alignment["indices_x"].isin(sel_layers_x))
                & (df_alignment["indices_y"].isin(sel_layers_y))
            ].copy()

        return sampled_df_alignment

    def _subsampled_loader(self, loader, max_samples: Optional[int]):
        """Return a DataLoader restricted to the first ``max_samples`` items.

        The returned loader wraps the same underlying dataset as ``loader``
        but delegates length to ``max_samples``. All attribute access falls
        through to the wrapped dataset so downstream code that reads
        ``dataset.df`` / ``dataset.name`` / ``dataset.tokenizer`` /
        ``dataset.apply_tokenizer`` still works. If ``max_samples`` is None
        or ``>=`` the dataset size, the original loader is returned unchanged.
        """
        base_dataset = loader.dataset
        n = len(base_dataset)
        if max_samples is None or max_samples >= n:
            return loader

        class _SubsetView:
            """Dataset proxy that truncates to the first ``k`` samples.

            The view forwards all attribute reads AND writes to the wrapped
            dataset so that ``loader.dataset.tokenizer = ...`` and
            ``loader.dataset.apply_tokenizer()`` mutate the real object's
            state. It only overrides ``__len__``, ``__getitem__`` and the
            ``df`` property (returning a sliced view).
            """

            _PROXY_ATTRS = {"_dataset", "_k"}

            def __init__(self, dataset, k):
                object.__setattr__(self, "_dataset", dataset)
                object.__setattr__(self, "_k", k)

            def __len__(self):
                return self._k

            def __getitem__(self, index):
                return self._dataset[index]

            def __getattr__(self, name):
                # only called when attribute is NOT found on self
                return getattr(self._dataset, name)

            def __setattr__(self, name, value):
                if name in type(self)._PROXY_ATTRS:
                    object.__setattr__(self, name, value)
                else:
                    setattr(self._dataset, name, value)

            @property
            def df(self):
                inner_df = getattr(self._dataset, "df", None)
                if inner_df is None:
                    return None
                return inner_df.iloc[: self._k].reset_index(drop=True)

        view = _SubsetView(base_dataset, max_samples)

        from torch.utils.data import DataLoader

        collate_fn = getattr(loader, "collate_fn", None)
        return DataLoader(
            view,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

    def _load_token_features_for_layer(
        self,
        img_layer_idx: int,
        txt_layer_idx: int,
    ):
        """Load / extract token features at the given layer pair.

        Returns a dict with keys:
            img_train, txt_train, txt_mask_train,
            img_val,   txt_val,   txt_mask_val

        Image features are (N, T_img, D_img) float tensors.
        Text features are (N, T_txt, D_txt) float tensors.
        Text masks are (N, T_txt) int64 tensors (1=valid, 0=pad).

        Image masks are not needed (ViT uses all 1+num_patches tokens).

        Pool/layer are passed explicitly to FeatureStore (token-level specs), so
        no in-place ``features`` config override is needed. It also respects the
        ``training.n_random_subsample_{train,val}`` limits by wrapping the
        loaders in a subset view — token features are heavy (ViT-S/14
        produces 1370 tokens per image at DINOv2's default 518×518 input),
        and the dry-run path would otherwise balloon disk + memory usage.
        """
        # cap extraction to the effective training subset size
        max_train = self.config["training"].get("n_random_subsample_train")
        max_val = self.config["training"].get("n_random_subsample_val")
        train_loader = self._subsampled_loader(self.train_dataset, max_train)
        val_loader = self._subsampled_loader(self.val_dataset, max_val)

        # Token-level (pool=none) specs pinned at the selected layers. The "image
        # side" follows x_modality (image or audio); audio uses layer_aud/clip tag.
        img_spec = FeatureSpec.for_training(
            self.config, self.x_modality, layer_index=img_layer_idx
        )
        txt_spec = FeatureSpec.for_training(
            self.config, "text", layer_index=txt_layer_idx
        )
        is_audio = self.x_modality == "audio"

        def _dataset_name(loader):
            ds = loader.dataset
            return ds.name if hasattr(ds, "name") else type(ds).__name__

        def _img(loader, split, n):
            suffix = img_spec.cache_suffix(split, subsample_n=n)
            if is_audio:
                return self.feature_store.get_audio_features(
                    loader=loader, aud_model_name=self.aud_model_name,
                    suffix=suffix, pool=img_spec.pool, layer_index=img_spec.layer_index,
                )
            return self.get_image_features(
                loader=loader, lvm_model_name=self.lvm_model_name,
                suffix=suffix, pool=img_spec.pool, layer_index=img_spec.layer_index,
            )

        def _img_mask(loader, split, n):
            # Image (ViT) uses all tokens -> no mask. Audio: load the sidecar saved
            # by get_audio_features (None when padding-free, e.g. Clotho).
            if not is_audio:
                return None
            return self.feature_store.load_audio_mask(
                self.aud_model_name, _dataset_name(loader),
                img_spec.cache_suffix(split, subsample_n=n),
            )

        def _txt(loader, split, n):
            return self.get_text_features(
                loader=loader,
                llm_model_name=self.llm_model_name,
                suffix=txt_spec.cache_suffix(split, subsample_n=n),
                pool=txt_spec.pool,
                layer_index=txt_spec.layer_index,
            )

        def _mask(loader, split, n):
            return self._load_or_build_text_mask(
                loader=loader,
                llm_model_name=self.llm_model_name,
                suffix=txt_spec.cache_suffix(split, subsample_n=n),
            )

        return {
            "img_train": _img(train_loader, "train", max_train),
            "txt_train": _txt(train_loader, "train", max_train),
            "txt_mask_train": _mask(train_loader, "train", max_train),
            "img_mask_train": _img_mask(train_loader, "train", max_train),
            "img_val": _img(val_loader, "val", max_val),
            "txt_val": _txt(val_loader, "val", max_val),
            "txt_mask_val": _mask(val_loader, "val", max_val),
            "img_mask_val": _img_mask(val_loader, "val", max_val),
        }

    def _load_or_build_text_mask(
        self, loader, llm_model_name: str, suffix: str,
    ) -> torch.Tensor:
        return self.feature_store.load_or_build_text_mask(
            loader, llm_model_name, suffix,
        )

    def _load_eval_token_features(
        self,
        eval_loader,
        img_layer_idx: int,
        txt_layer_idx: int,
    ):
        """Load (or extract) token features + masks for a retrieval eval set.

        Pool/layer are passed explicitly to FeatureStore (token-level specs) with
        a distinct ``eval-*`` suffix so it does not collide with training caches.

        Returns ``(img_feats, txt_feats, txt_mask, x_mask)``. ``x_mask`` is the
        non-text side's padding mask (True=valid): the audio padding mask when
        ``x_modality == "audio"``, else None. It is also None for an audio eval set
        with no padding at all -- Clotho clips are all >= clip_seconds so the
        waveform transform only crops, and ``get_audio_features`` writes no sidecar.
        A missing mask means "all tokens valid", NOT an error (agreed protocol).
        """
        is_audio = self.x_modality == "audio"
        # The non-text side follows x_modality, so audio reads layer_aud / pool_aud
        # and gets the -c{clip_seconds} cache tag (mirrors the training path in
        # _load_token_features_for_layer).
        img_spec = FeatureSpec.for_retrieval(
            self.config, self.x_modality, layer_index=img_layer_idx
        )
        txt_spec = FeatureSpec.for_retrieval(
            self.config, "text", layer_index=txt_layer_idx
        )
        ds = eval_loader.dataset
        ds_name = ds.name if hasattr(ds, "name") else type(ds).__name__
        # Eval cache MUST stay aligned 1:1 with the eval text cache (same row
        # count) because the retrieval per-batch loop slices both with a shared
        # `i` index. Disable image dedup here.
        x_mask = None
        if is_audio:
            img_feats = self.feature_store.get_audio_features(
                loader=eval_loader,
                aud_model_name=self.aud_model_name,
                suffix=img_spec.cache_suffix("eval"),
                pool=img_spec.pool,
                layer_index=img_spec.layer_index,
            )
            x_mask = self.feature_store.load_audio_mask(
                self.aud_model_name, ds_name, img_spec.cache_suffix("eval")
            )
        else:
            img_feats = self.get_image_features(
                loader=eval_loader,
                lvm_model_name=self.lvm_model_name,
                suffix=img_spec.cache_suffix("eval"),
                pool=img_spec.pool,
                layer_index=img_spec.layer_index,
                allow_image_dedup=False,
            )
        txt_feats = self.get_text_features(
            loader=eval_loader,
            llm_model_name=self.llm_model_name,
            suffix=txt_spec.cache_suffix("eval"),
            pool=txt_spec.pool,
            layer_index=txt_spec.layer_index,
        )
        txt_mask = self._load_or_build_text_mask(
            loader=eval_loader,
            llm_model_name=self.llm_model_name,
            suffix=txt_spec.cache_suffix("eval"),
        )
        return img_feats, txt_feats, txt_mask, x_mask

    def prepare_features(
        self,
        n_random_subsample_train: Optional[int] = None,
        n_random_subsample_val: Optional[int] = None,
        additional_unimodal_data: Optional[Dict[str, list]] = None,
        n_random_additional_feats: Optional[int] = None,
    ) -> "PreparedFeatures":
        """Build the fully prepared training features for one layer pair.

        Loads the val/train image+text features (CLS view or unified-cache
        view; token mode defers to the per-pair token load), applies
        ``drop_duplicates`` dedup and ``n_random_subsample_*``, gathers any
        additional unimodal data, picks the single layer pair to train (errors
        on a multi-pair sweep), then slices / token-loads / augments that pair.
        Returns a :class:`PreparedFeatures` that ``_train_layer_pair`` trains on
        directly. This is also the extraction-stage entry point — running it
        materialises every cache the training stage needs.

        Reading + writing ``self.{image,text}_features_{train,val}`` is
        intentional — it is the in-process feature cache fit() relied on.
        """
        # pre-compute the embeddings from both modalities
        # first embed the validation set since we're returning
        # the models for the training set
        # Only tag the cache with layer index when using single-layer
        # (pool=none) extraction. pool=cls/avg features include all layers,
        # so the suffix must stay layer-agnostic to hit the shared cache.
        # img_size in the suffix guards against mixing 224 and 518 caches.
        pool_img = self.config["features"]["pool_img"]
        pool_txt = self.config["features"]["pool_txt"]
        img_size_cfg = self.config["features"].get("img_size")
        res_tag = f"-r{int(img_size_cfg)}" if img_size_cfg is not None else ""
        cfg_layer_img = self.config["features"].get("layer_img")
        cfg_layer_txt = self.config["features"].get("layer_txt")

        # When token_level=true, skip the CLS pre-load entirely — the token
        # override later in fit() supplies the real (N, T, D) tensors and the
        # CLS pre-load would be wasted compute. Otherwise (CLS mode) the pooled
        # cache is loaded via get_{image,text}_features (load-or-extract).
        token_level_cfg = self.token_level

        # SELECTION suffix. Token vs CLS is decided by token_level (not by pool),
        # so pool_img is always cls/avg here. On the token path this suffix is
        # unused: the token branch below returns None and the real tokens load
        # later via _load_token_features_for_layer.
        image_val_suffix = f"val-{pool_img}"
        if self.image_features_val is None:
            image_val_suffix += res_tag

            if token_level_cfg and cfg_layer_img is not None:
                # Token mode: the real (N, T, D) tokens for the chosen layer
                # are loaded later in _train_layer_pair. Skip the CLS
                # pre-load entirely — None flows through the (count-based)
                # dedup / subsample below and the per-pair loop fills it in.
                image_features_val = None
            else:
                # CLS mode: load the pooled cache (or extract if absent). Any
                # per-pair rows are deduped to unique by the mask below.
                image_features_val = self.get_image_features(
                    loader=self.val_dataset,
                    lvm_model_name=self.lvm_model_name,
                    suffix=image_val_suffix,
                )
        else:
            image_features_val = self.image_features_val

        # SELECTION suffix (text has no resolution tag); pool_txt is always avg.
        text_val_suffix = f"val-{pool_txt}"
        if self.text_features_val is None:
            if token_level_cfg and cfg_layer_txt is not None:
                # Token mode: real tokens loaded later in _train_layer_pair.
                text_features_val = None
            else:
                # CLS mode: load the pooled cache (or extract if absent).
                text_features_val = self.get_text_features(
                    loader=self.val_dataset,
                    llm_model_name=self.llm_model_name,
                    suffix=text_val_suffix,
                )
        else:
            text_features_val = self.text_features_val

        if self.image_features_train is None:
            if token_level_cfg and cfg_layer_img is not None:
                # Token mode: real tokens loaded later in _train_layer_pair.
                image_features_train = None
            else:
                # CLS mode: load the pooled cache (or extract if absent).
                image_features_train = self.get_image_features(
                    loader=self.train_dataset,
                    lvm_model_name=self.lvm_model_name,
                    suffix=image_val_suffix.replace("val-", "train-"),
                )
        else:
            image_features_train = self.image_features_train

        if self.text_features_train is None:
            if token_level_cfg and cfg_layer_txt is not None:
                # Token mode: real tokens loaded later in _train_layer_pair.
                text_features_train = None
            else:
                # CLS mode: load the pooled cache (or extract if absent).
                text_features_train = self.get_text_features(
                    loader=self.train_dataset,
                    llm_model_name=self.llm_model_name,
                    suffix=text_val_suffix.replace("val-", "train-"),
                )
        else:
            text_features_train = self.text_features_train

        # cache features if wanted
        self.image_features_val = image_features_val
        self.image_features_train = image_features_train
        self.text_features_val = text_features_val
        self.text_features_train = text_features_train

        # Compute drop_duplicates index masks ONCE so both the CLS path
        # (mutates here) and the token-level override (later in the
        # combo loop) can apply the same selection. Without this, the
        # token override would silently bypass dedup and train on the
        # full caption-image cross product (591K) instead of the
        # deduped 118K.
        sel_train_indices = None
        sel_val_indices = None
        if (
            self.config["training"]["drop_duplicates"]
            and hasattr(self.train_dataset.dataset, "df")
            and "image_path" in self.train_dataset.dataset.df.columns
        ):
            sel_train_indices = (
                self.train_dataset.dataset.df.groupby("image_path").cumcount()
                < self.config["training"]["n_dup_samples"]
            )
            sel_val_indices = (
                self.val_dataset.dataset.df.groupby("image_path").cumcount()
                < self.config["training"]["n_dup_samples"]
            )

        # Apply the dedup mask per-tensor: when image was deduped at
        # extraction time (118K rows) but text is still 591K, we apply
        # the mask only to the tensor whose row count matches the mask
        # length. After this block all four tensors are at the same
        # row count.
        def _apply_if_full(tensor, mask_full, mask_bool):
            if (
                mask_bool is not None
                and tensor is not None
                and tensor.shape[0] == mask_full
            ):
                return tensor[mask_bool]
            return tensor

        if sel_train_indices is not None:
            full_train_n = len(sel_train_indices)
            image_features_train = _apply_if_full(
                image_features_train, full_train_n, sel_train_indices
            )
            text_features_train = _apply_if_full(
                text_features_train, full_train_n, sel_train_indices
            )
        if sel_val_indices is not None:
            full_val_n = len(sel_val_indices)
            image_features_val = _apply_if_full(
                image_features_val, full_val_n, sel_val_indices
            )
            text_features_val = _apply_if_full(
                text_features_val, full_val_n, sel_val_indices
            )

        # check that we have the same samples — assertion AFTER dedup so
        # the deduped-image-extraction case (118K vs 591K pre-dedup) is
        # handled correctly. Skipped in token mode where features are None
        # (the real tokens are size-checked in _train_layer_pair instead).
        if image_features_train is not None and text_features_train is not None:
            assert image_features_train.shape[0] == text_features_train.shape[0]
        if image_features_val is not None and text_features_val is not None:
            assert image_features_val.shape[0] == text_features_val.shape[0]

        # Post-dedup row count per split. In token mode the features are None
        # (no CLS stub), so derive the count the way the old stub would have
        # ended up: full dataset length, reduced by the dedup mask when it
        # applies (mirrors _apply_if_full's shape==full_n guard). Keeping the
        # torch.randperm(n) calls below identical in count + order preserves
        # the global RNG stream the alignment-layer init depends on.
        def _post_dedup_rows(feats, sel, loader):
            if feats is not None:
                return feats.shape[0]
            n_full = len(loader.dataset)
            if sel is not None and len(sel) == n_full:
                return int(sel.values.sum())
            return n_full

        n_train_rows = _post_dedup_rows(
            image_features_train, sel_train_indices, self.train_dataset
        )
        n_val_rows = _post_dedup_rows(
            image_features_val, sel_val_indices, self.val_dataset
        )

        # remember the subsample permutations so token-level loading can
        # replay them on the fresh token tensors
        token_subsample_train_idx = None
        token_subsample_val_idx = None
        if (
            n_random_subsample_train is not None
            and n_random_subsample_train < n_train_rows
        ):
            logger.debug(f"Subsampling train set to {n_random_subsample_train}")
            self.n_random_subsample_train = n_random_subsample_train
            wandb.run.tags = wandb.run.tags + (
                f"TRAIN subsample {n_random_subsample_train}",
            )

            random_sequence = torch.randperm(n_train_rows)[
                :n_random_subsample_train
            ]
            if image_features_train is not None:
                image_features_train = image_features_train[random_sequence]
                text_features_train = text_features_train[random_sequence]
            token_subsample_train_idx = random_sequence
        if (
            n_random_subsample_val is not None
            and n_random_subsample_val < n_val_rows
        ):
            logger.debug(f"Subsampling validation set to {n_random_subsample_val}")
            self.n_random_subsample_val = n_random_subsample_val
            wandb.run.tags = wandb.run.tags + (
                f"VAL subsample {n_random_subsample_val}",
            )

            random_sequence = torch.randperm(n_val_rows)[
                :n_random_subsample_val
            ]
            if image_features_val is not None:
                image_features_val = image_features_val[random_sequence]
                text_features_val = text_features_val[random_sequence]
            token_subsample_val_idx = random_sequence

        if image_features_train is not None:
            logger.debug(
                f"TRAIN - img: {image_features_train.shape}, "
                f"txt: {text_features_train.shape}"
            )
            logger.debug(
                f"VAL - img: {image_features_val.shape}, "
                f"txt: {text_features_val.shape}"
            )

        # additional unimodal data
        additional_image_features = None
        additional_text_features = None
        if additional_unimodal_data is not None:
            additional_image_features = []
            additional_text_features = []
            for modality, modality_datasets in additional_unimodal_data.items():
                for m_dataset_name, m_dataset in modality_datasets:
                    if modality == "text":
                        add_text_features = self.get_text_features(
                            loader=m_dataset,
                            llm_model_name=self.llm_model_name,
                            suffix=text_val_suffix.replace("val-", "train-"),
                            dataset_name=m_dataset_name,
                        )
                        additional_text_features.append(add_text_features)
                    else:
                        add_image_features = self.get_image_features(
                            loader=m_dataset,
                            lvm_model_name=self.lvm_model_name,
                            suffix=image_val_suffix.replace("val-", "train-"),
                            dataset_name=m_dataset_name,
                        )
                        additional_image_features.append(add_image_features)
            if len(additional_image_features) > 0:
                additional_image_features = torch.cat(additional_image_features).cpu()
            else:
                additional_image_features = None
            if len(additional_text_features) > 0:
                additional_text_features = torch.cat(additional_text_features).cpu()
            else:
                additional_text_features = None

        # only compute the best alignment if not specified
        if (
            self.config["features"].get("layer_img") is None
            and self.config["features"].get("layer_txt") is None
        ):
            sampled_df_alignment = self.compute_layer_alignment(
                image_features=image_features_train,
                text_features=text_features_train,
            )
        else:
            sampled_df_alignment = pd.DataFrame(columns=["indices", "alignment_score"])
            sampled_df_alignment.loc[len(sampled_df_alignment)] = [
                (
                    self.config["features"]["layer_img"],
                    self.config["features"]["layer_txt"],
                ),
                np.nan,
            ]

        print(sampled_df_alignment)
        if len(sampled_df_alignment) > 1:
            raise ValueError(
                "prepare_features supports a single (image, text) layer "
                f"pair; got {len(sampled_df_alignment)} pairs. Multi-pair "
                "layer sweeps (best_only=false / last_only=false) are not "
                "supported by the eager prepare path."
            )
        layer_series = sampled_df_alignment.iloc[0]
        layer_comb = layer_series["indices"]
        image_layer_idx, text_layer_idx = layer_comb
        layer_comb_score = layer_series["alignment_score"]
        layer_comb_str = f"img_{image_layer_idx}_txt_{text_layer_idx}"

        # Slice features at the chosen layer. Inputs may be:
        #  - (N, L, D) legacy multi-layer CLS extraction
        #  - (N, D)    derived from unified token cache (single-layer CLS)
        #  - (N, 1)    placeholder when token_level skips the CLS pre-load
        def _layer_slice(feats, idx):
            if feats is None:
                # token mode: prepare_features no longer builds a CLS stub;
                # the real (N, T, D) tokens replace this in the token branch.
                return None
            if feats.ndim == 2:
                return feats
            return feats[:, idx, :]

        layer_image_features_train = _layer_slice(
            image_features_train, image_layer_idx
        )
        layer_text_features_train = _layer_slice(
            text_features_train, text_layer_idx
        )
        layer_image_features_val = _layer_slice(
            image_features_val, image_layer_idx
        )
        layer_text_features_val = _layer_slice(
            text_features_val, text_layer_idx
        )

        # Token-level override: replace the (N, D) CLS slices with
        # (N, T, D) token features for the selected layer, plus masks.
        token_level = self.token_level
        layer_text_mask_train = None
        layer_text_mask_val = None
        layer_image_mask_train = None
        layer_image_mask_val = None
        if token_level:
            # Free the all-layer pooled caches (train-cls / train-avg) and their
            # layer-slice views BEFORE loading the token features. The override
            # below replaces every layer_* slice with token tensors, so the
            # pooled features are dead weight from here on. On a no-pin run the
            # selection step loaded ~85 GB of pooled features; holding them while
            # mmapping the large (100+ GB) text token cache blows the box's
            # memory ceiling and the mmap is refused with ENOMEM. Dropping them
            # first gives the token mmap full headroom. (Pinned runs never load
            # the pooled caches, so this is a harmless no-op for them.)
            layer_image_features_train = layer_image_features_val = None
            layer_text_features_train = layer_text_features_val = None
            image_features_train = image_features_val = None
            text_features_train = text_features_val = None
            self.image_features_train = self.image_features_val = None
            self.text_features_train = self.text_features_val = None
            gc.collect()

            token_bundle = self._load_token_features_for_layer(
                img_layer_idx=image_layer_idx,
                txt_layer_idx=text_layer_idx,
            )
            layer_image_features_train = token_bundle["img_train"]
            layer_text_features_train = token_bundle["txt_train"]
            layer_image_features_val = token_bundle["img_val"]
            layer_text_features_val = token_bundle["txt_val"]
            layer_text_mask_train = token_bundle["txt_mask_train"]
            layer_text_mask_val = token_bundle["txt_mask_val"]
            layer_image_mask_train = token_bundle["img_mask_train"]
            layer_image_mask_val = token_bundle["img_mask_val"]

            # Apply drop_duplicates to token features so the token
            # path matches the CLS path's caption-image dedup
            # (591K -> 118K for COCO). Each tensor's shape is checked
            # independently against len(sel_*_indices) — that gates
            # both the legacy "everything full" case and the new
            # "image was deduped at extraction" case where the image
            # tensor is already 118K but text / mask are still 591K.
            def _apply_if_full(tensor, mask_full, mask_bool):
                if (
                    mask_bool is not None
                    and tensor is not None
                    and tensor.shape[0] == mask_full
                ):
                    return tensor[mask_bool]
                return tensor

            if sel_train_indices is not None:
                full_train_n = len(sel_train_indices)
                layer_image_features_train = _apply_if_full(
                    layer_image_features_train, full_train_n, sel_train_indices
                )
                layer_text_features_train = _apply_if_full(
                    layer_text_features_train, full_train_n, sel_train_indices
                )
                layer_text_mask_train = _apply_if_full(
                    layer_text_mask_train, full_train_n, sel_train_indices
                )
                layer_image_mask_train = _apply_if_full(
                    layer_image_mask_train, full_train_n, sel_train_indices
                )
            if sel_val_indices is not None:
                full_val_n = len(sel_val_indices)
                layer_image_features_val = _apply_if_full(
                    layer_image_features_val, full_val_n, sel_val_indices
                )
                layer_text_features_val = _apply_if_full(
                    layer_text_features_val, full_val_n, sel_val_indices
                )
                layer_text_mask_val = _apply_if_full(
                    layer_text_mask_val, full_val_n, sel_val_indices
                )
                layer_image_mask_val = _apply_if_full(
                    layer_image_mask_val, full_val_n, sel_val_indices
                )

            # NOTE: in token_level mode the `_load_token_features_for_layer`
            # helper already applies the ``n_random_subsample_*`` cap at
            # extraction time (first-N view on the dataloader) to avoid
            # materialising 100+ GB of full-dataset tokens. The per-tensor
            # shape check above guards against double-application:
            #   - subset extraction (`-n{N}` cache) shape != full df ->
            #     dedup silently skipped (the subset is already sized)
            #   - dedup-at-extraction image cache is already 118K and
            #     != full 591K -> dedup silently skipped on image only,
            #     still applied to the still-full text + mask tensors

            # Apply fit-time subsampling to token features (mirrors
            # the CLS-level subsampling done earlier in fit()).
            if token_subsample_train_idx is not None:
                n_tok = layer_image_features_train.shape[0]
                valid = token_subsample_train_idx[token_subsample_train_idx < n_tok]
                if len(valid) < n_tok:
                    logger.debug(
                        f"Subsampling token train: {n_tok} -> {len(valid)}"
                    )
                    layer_image_features_train = layer_image_features_train[valid]
                    layer_text_features_train = layer_text_features_train[valid]
                    if layer_text_mask_train is not None:
                        layer_text_mask_train = layer_text_mask_train[valid]
                    if layer_image_mask_train is not None:
                        layer_image_mask_train = layer_image_mask_train[valid]

            logger.debug(
                f"TOKEN TRAIN - img: {tuple(layer_image_features_train.shape)}, "
                f"txt: {tuple(layer_text_features_train.shape)}, "
                f"txt_mask: {tuple(layer_text_mask_train.shape)}"
            )
            logger.debug(
                f"TOKEN VAL - img: {tuple(layer_image_features_val.shape)}, "
                f"txt: {tuple(layer_text_features_val.shape)}, "
                f"txt_mask: {tuple(layer_text_mask_val.shape)}"
            )

        layer_additional_image_features = None
        if additional_image_features is not None:
            layer_additional_image_features = additional_image_features[
                :, image_layer_idx, :
            ]

        layer_additional_text_features = None
        if additional_text_features is not None:
            layer_additional_text_features = additional_text_features[
                :, text_layer_idx, :
            ]

        # Release the whole-set CLS tensors now that this layer pair's
        # training tensors (layer_* slices / token tensors) are materialised.
        # Single layer pair only (guarded above), so this always runs.
        del image_features_train, text_features_train
        del image_features_val, text_features_val
        if additional_image_features is not None:
            del additional_image_features
        if additional_text_features is not None:
            del additional_text_features

        l_add_img_feats = []
        for add_img_feat_paths in self.config["features"].get(
            "add_img_feat_paths", []
        ):
            if Path(add_img_feat_paths).exists():
                add_img_feats = torch.load(add_img_feat_paths, weights_only=False)[
                    "image_feats"
                ]
                l_add_img_feats.append(add_img_feats)
                logger.debug(f"Loaded features from: {add_img_feat_paths}")
        if len(l_add_img_feats) > 1:
            l_add_img_feats = torch.cat(l_add_img_feats, dim=0)

        l_add_txt_feats = []
        for add_txt_feat_paths in self.config["features"].get(
            "add_txt_feat_paths", []
        ):
            if Path(add_txt_feat_paths).exists():
                add_txt_feats = torch.load(add_txt_feat_paths, weights_only=False)[
                    "text_feats"
                ]
                l_add_txt_feats.append(add_txt_feats)
                logger.debug(f"Loaded features from: {add_txt_feat_paths}")
        if len(l_add_txt_feats) > 1:
            l_add_txt_feats = torch.cat(l_add_txt_feats, dim=0)

        if n_random_additional_feats == 0:
            del l_add_img_feats, l_add_txt_feats
        else:
            if (
                n_random_additional_feats is not None
                and n_random_additional_feats < l_add_img_feats.shape[0]
            ):
                logger.debug(f"Subsampling LAION to {n_random_additional_feats}")
                wandb.run.tags = wandb.run.tags + (
                    f"LAION subsample {n_random_additional_feats}",
                )
                random_sequence = torch.randperm(l_add_img_feats.shape[0])[
                    :n_random_additional_feats
                ]
                l_add_img_feats = l_add_img_feats[random_sequence]
                l_add_txt_feats = l_add_txt_feats[random_sequence]
            if len(l_add_img_feats) > 1:
                layer_image_features_train = torch.cat(
                    (layer_image_features_train, l_add_img_feats), dim=0
                )
                logger.debug(
                    f"New train dim image: {layer_image_features_train.shape}"
                )
            if len(l_add_txt_feats) > 1:
                layer_text_features_train = torch.cat(
                    (layer_text_features_train, l_add_txt_feats), dim=0
                )
                logger.debug(
                    f"New train dim text: {layer_text_features_train.shape}"
                )

        log_dict = {
            f"{layer_comb_str}/meta/layer_comb": layer_comb,
            f"{layer_comb_str}/meta/layer_comb_score": layer_comb_score,
        }
        if self.n_random_subsample_train is not None:
            log_dict["meta/n_random_subsample_train"] = (
                self.n_random_subsample_train
            )
        if self.n_random_subsample_val is not None:
            log_dict["meta/n_random_subsample_val"] = self.n_random_subsample_val

        if (
            self.config["training"]["visualize_original_embeddings"]
            and not token_level
        ):
            # visualize the original embedding space (2D only)
            fig_emb_image = embedding_plot(
                X=layer_image_features_val.float().numpy(),
                return_figure=True,
            )
            fig_emb_text = embedding_plot(
                X=layer_text_features_val.float().numpy(),
                return_figure=True,
            )
            log_dict[f"{layer_comb_str}/embedding_plot/val_original_emb_image"] = (
                wandb.Image(fig_emb_image)
            )
            log_dict[f"{layer_comb_str}/embedding_plot/val_original_emb_text"] = (
                wandb.Image(fig_emb_text)
            )
            plt.close(fig_emb_image)
            plt.close(fig_emb_text)
        if self.wandb_logging:
            wandb.log(log_dict)
        del log_dict

        # Features for this layer pair are fully prepared (sliced / token-loaded
        # / deduped / subsampled / augmented). The extraction stage stops here;
        # _train_layer_pair consumes this to build + train the alignment layers.
        return PreparedFeatures(
            layer_comb=layer_comb,
            layer_comb_score=layer_comb_score,
            layer_comb_str=layer_comb_str,
            image_features_train=layer_image_features_train,
            text_features_train=layer_text_features_train,
            image_features_val=layer_image_features_val,
            text_features_val=layer_text_features_val,
            text_mask_train=layer_text_mask_train,
            text_mask_val=layer_text_mask_val,
            additional_image_features=layer_additional_image_features,
            additional_text_features=layer_additional_text_features,
            image_mask_train=layer_image_mask_train,
            image_mask_val=layer_image_mask_val,
        )

    def fit(
        self,
        n_random_subsample_train: Optional[int] = None,
        n_random_subsample_val: Optional[int] = None,
        additional_unimodal_data: Optional[Dict[str, list]] = None,
        n_random_additional_feats: Optional[int] = None,
    ):
        prepared = self.prepare_features(
            n_random_subsample_train=n_random_subsample_train,
            n_random_subsample_val=n_random_subsample_val,
            additional_unimodal_data=additional_unimodal_data,
            n_random_additional_feats=n_random_additional_feats,
        )
        self._train_layer_pair(prepared)
        # stop the wandb run
        wandb.run.finish()
        wandb.finish()

    def _train_layer_pair(self, prepared: "PreparedFeatures"):
        """fit phase D: build + train the alignment layers for one layer pair.

        Consumes the fully prepared features from ``prepare_features`` (already
        sliced / token-loaded / deduped / subsampled / augmented), builds the
        loss + alignment layers + optimiser, runs the epoch loop, then
        checkpoints and evaluates. Adds no feature preparation of its own.
        """
        layer_comb = prepared.layer_comb
        layer_comb_score = prepared.layer_comb_score
        layer_comb_str = prepared.layer_comb_str
        layer_image_features_train = prepared.image_features_train
        layer_text_features_train = prepared.text_features_train
        layer_image_features_val = prepared.image_features_val
        layer_text_features_val = prepared.text_features_val
        layer_text_mask_train = prepared.text_mask_train
        layer_text_mask_val = prepared.text_mask_val
        layer_image_mask_train = prepared.image_mask_train
        layer_image_mask_val = prepared.image_mask_val
        layer_additional_image_features = prepared.additional_image_features
        layer_additional_text_features = prepared.additional_text_features
        token_level = self.token_level

        logger.info(
            f"Training alignment for layers {layer_comb} (score: {layer_comb_score:.4f})"
        )

        # input_dim comes from the actual features being trained on — in token
        # mode these are the (N, T, D) tensors for this layer pair, so the
        # embedding dim is only known here.
        image_dim = layer_image_features_train.shape[-1]
        text_dim = layer_text_features_train.shape[-1]

        # define the loss function
        loss_name = self.config["training"].get("clip_loss_name", "CLIPLoss")
        if loss_name == "SigLipLoss":
            self.loss = SigLipLoss(
                structure_lambda=self.config["training"]["clip_loss"].get("structure_lambda", 0),
            ).to(self.device)
        else:
            self.loss = CLIPLoss(
                **self.config["training"]["clip_loss"],
            ).to(self.device)

        alignment_image = AlignmentFactory.create(
            self.config["training"]["alignment_layer_name"],
            input_dim=image_dim,
            **self.config["training"]["alignment_layer_kwargs"],
        ).float()
        alignment_text = AlignmentFactory.create(
            self.config["training"]["alignment_layer_name"],
            input_dim=text_dim,
            **self.config["training"]["alignment_layer_kwargs"],
        ).float()
        # Some alignment layers (e.g. FAAlignmentLayer) need to
        # know which modality they serve because they hold both modalities'
        # components in a single class. Backwards compatible: layers that
        # don't define set_modality see no change.
        if hasattr(alignment_image, "set_modality"):
            alignment_image.set_modality("image")
        if hasattr(alignment_text, "set_modality"):
            alignment_text.set_modality("text")

        # Stage 1 `aud_txtfix` (3.2): reuse the image–text checkpoint's TEXT side
        # verbatim and freeze it, so audio aligns to the SAME text anchors images
        # did (the shared-anchor bridge). Opt-in via training.init_text_anchors_from
        # = <bl_raw ckpt>; absent it, text stays random-init + trainable (= aud_sep
        # 3.1, byte-identical to before). We load bl_raw's alignment_text and copy
        # its full state (A_T0 anchors + any feature_transform) so A_T == A_T0
        # exactly, then freeze EVERY text param (spec §3.2); the optimiser's
        # requires_grad filter then trains only the audio side.
        self._frozen_text_anchors_ref = None
        self._cov_reg = None
        init_text_from = self.config["training"].get("init_text_anchors_from")
        if init_text_from:
            if self.config["training"].get("fix_anchors_modality") or self.config[
                "training"
            ].get("fix_anchors", False):
                raise ValueError(
                    "init_text_anchors_from is incompatible with "
                    "fix_anchors / fix_anchors_modality."
                )
            _ck = torch.load(init_text_from, map_location="cpu", weights_only=False)
            _src_text = load_alignment_layer(_ck["alignment_text"], "text", "cpu")
            alignment_text.load_state_dict(_src_text.state_dict())
            # 3.2 aud_txtfix FREEZES (freeze_text_anchors default True); 3.3c aud_txtcov
            # keeps A_T0 as INIT but trains it under a covariance keep-penalty.
            if self.config["training"].get("freeze_text_anchors", True):
                for _p in alignment_text.parameters():
                    _p.requires_grad_(False)
                self._frozen_text_anchors_ref = alignment_text.anchors.detach().clone()
                logger.info(
                    f"3.2 aud_txtfix: loaded + froze text anchors A_T0 "
                    f"{tuple(self._frozen_text_anchors_ref.shape)} from {init_text_from}"
                )
            else:
                logger.info(f"loaded text anchors A_T0 (trainable) from {init_text_from}")
            # §3.3c aud_txtcov: covariance keep-penalty on the (trainable) text anchors.
            # L = InfoNCE + λ·L_keep/δ², L_keep = mean_k (â_k-â_k0)ᵀ Σ_T (â_k-â_k0),
            # δ = ratio·σ (ratio set by the calibration sweep). λ=1.
            if self.config["training"].get("text_anchor_reg") == "cov":
                _st = torch.load(
                    self.config["training"]["cov_stats_path"], weights_only=False
                )
                _ratio = self.config["training"].get("text_anchor_reg_ratio")
                if _ratio is None:
                    raise ValueError(
                        "text_anchor_reg=cov needs training.text_anchor_reg_ratio "
                        "(δ = ratio·σ); pick it from the perturbation sweep table."
                    )
                _delta = float(_ratio) * _st["sigma_mean"]
                _lam = float(self.config["training"].get("text_anchor_reg_lambda", 1.0))
                self._cov_reg = {
                    "Sigma": _st["Sigma_T"].float().to(self.device),
                    "mu": _st["mu_hat"].float().to(self.device),
                    "ref": F.normalize(
                        alignment_text.anchors.detach(), dim=-1
                    ).to(self.device),
                    "delta": _delta, "sigma": _st["sigma_mean"],
                    "ratio": float(_ratio), "lam": _lam,
                }
                self._cov_step = 0
                logger.info(
                    f"3.3c aud_txtcov: cov keep-penalty ratio={_ratio} "
                    f"σ={_st['sigma_mean']:.4f} δ={_delta:.5f} λ={_lam}"
                )

        # Asymmetric fixed-anchor ablation: freeze ONLY one modality's anchors
        # (data-paired, ASIF-style) and train the other normally. This is NOT the
        # symmetric `fix_anchors` short-circuit below — here there ARE trainable
        # params (the learnable modality), so we install + freeze one side and
        # then fall through to the normal optimisation loop.
        fix_modality = self.config["training"].get("fix_anchors_modality")
        if fix_modality in ("image", "text"):
            if self.config["training"].get("fix_anchors", False):
                raise ValueError(
                    "Set either fix_anchors (symmetric, both frozen) or "
                    "fix_anchors_modality (asymmetric, one frozen) — not both."
                )
            self._install_fixed_anchor_set(
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                fixed_modalities={fix_modality},
                image_features_train=layer_image_features_train,
                text_features_train=layer_text_features_train,
                text_mask_train=layer_text_mask_train,
            )
        elif self.config["training"].get("text_feature_transform", "none") in (
            "center",
            "whiten",
        ) or self.config["training"].get("image_feature_transform", "none") in (
            "center",
            "whiten",
        ):
            # Both-learnable (no fixed modality) + feature conditioning on the
            # LEARNABLE side(s), text and/or image (PARAM whitens each space with
            # its own stats). Anchors stay learnable (trained in the conditioned
            # space). Tests whether whitening helps when anchors can adapt.
            _tmode = self.config["training"].get("text_feature_transform", "none")
            _imode = self.config["training"].get("image_feature_transform", "none")
            if _tmode in ("center", "whiten"):
                _reduce = (
                    "last" if self.config["features"].get("pool_txt") == "last" else "mean"
                )
                _m, _W = self._fit_feature_transform(
                    layer_text_features_train, layer_text_mask_train, _tmode, _reduce
                )
                alignment_text.set_feature_transform(_m, _W)
            if _imode in ("center", "whiten"):
                _m, _W = self._fit_feature_transform(
                    layer_image_features_train, None, _imode, "mean"
                )
                alignment_image.set_feature_transform(_m, _W)
            logger.info(
                f"both-learnable transform text={_tmode}/image={_imode}: "
                f"conditioned learnable input(s); anchors learnable"
            )

        # ASIF-style fixed-anchor baseline (Flavor A): install frozen anchors
        # sampled from ground-truth pairs and skip training entirely. With
        # projection-free layers and frozen anchors there are no trainable
        # parameters, so there is nothing to optimise — we go straight to a
        # checkpoint in the normal format, which src/eval.py loads unchanged.
        if self.config["training"].get("fix_anchors", False):
            self._install_and_checkpoint_fixed_anchors(
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                image_features_train=layer_image_features_train,
                text_features_train=layer_text_features_train,
                text_mask_train=layer_text_mask_train,
                image_features_val=layer_image_features_val,
                text_features_val=layer_text_features_val,
                text_mask_val=layer_text_mask_val,
                layer_comb=layer_comb,
                layer_comb_score=layer_comb_score,
                layer_comb_str=layer_comb_str,
                image_dim=image_dim,
                text_dim=text_dim,
            )
            return

        if self.config["training"]["wandb_watch"]:
            wandb.watch(models=[alignment_image, alignment_text], log="all")

        if self.print_model_summary and not token_level:
            print("*" * 20 + " Alignment Image " + "*" * 20)
            input_size = (self.train_batch_size,)
            summary(
                alignment_image,
                input_size=input_size + (image_dim,),
                col_names=["input_size", "output_size", "num_params", "trainable"],
            )
            print("*" * 20 + " Alignment Text " + "*" * 20)
            summary(
                alignment_text,
                input_size=input_size + (text_dim,),
                col_names=["input_size", "output_size", "num_params", "trainable"],
            )
        elif self.print_model_summary and token_level:
            # torchinfo.summary with mask kwarg is awkward; just print parameter counts
            n_img = sum(p.numel() for p in alignment_image.parameters())
            n_txt = sum(p.numel() for p in alignment_text.parameters())
            print(
                f"[token_level] alignment_image params={n_img}, "
                f"alignment_text params={n_txt}, "
                f"img_tokens={tuple(layer_image_features_train.shape)}, "
                f"txt_tokens={tuple(layer_text_features_train.shape)}"
            )

        optimizer_cls = get_optimizer_type(
            optimizer_name=self.config["training"]["optimizer_name"].lower(),
        )
        if self.config["training"].get("use_lr_finder", False):
            logger.debug("Running learning rate finder...")
            optimal_lr = self.find_optimal_learning_rate(
                image_features_train=layer_image_features_train,
                text_features_train=layer_text_features_train,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                optimizer_cls=optimizer_cls,
                wandb_prefix=f"{layer_comb_str}/",
                text_mask_train=layer_text_mask_train,
                **self.config["training"]["lr_finder"],
            )
            logger.debug(f"LR finder complete. Using learning rate: {optimal_lr}")
            self.config["training"]["learning_rate"] = optimal_lr

        # Filter by requires_grad so a frozen modality (asymmetric ablation) is
        # not handed to the optimiser. Normal runs have every param trainable, so
        # this is a no-op for them.
        params = [
            p
            for p in list(alignment_image.parameters())
            + list(alignment_text.parameters())
            if p.requires_grad
        ]
        if hasattr(self.loss, "logit_scale"):
            params += list(self.loss.parameters())

        optimizer = optimizer_cls(
            params=params,
            lr=self.config["training"]["learning_rate"],
            **self.config["training"]["optimizer_kwargs"],
        )
        if self.config["training"]["scheduler_name"] is None:
            scheduler = None
        elif self.config["training"]["scheduler_name"] == "CosineAnnealingLR":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer,
                T_max=self.config["training"]["scheduler_epoch_cycles"]
                * max(
                    (len(layer_image_features_train) // self.train_batch_size), 1
                ),
            )
        else:
            raise ValueError(
                f"Unknown learning rate scheduler: {self.config['training']['scheduler_name']}"
            )

        if self.config["training"]["early_stopping"]:
            early_stopping = EarlyStopping(
                patience=self.config["training"]["early_stopping_patience"],
                min_delta=self.config["training"].get("early_stopping_min_delta", 0),
                log_messages=True,
            )
        best_epoch = 0
        best_val_loss = float("inf")
        best_weights_alignment_image = copy.deepcopy(alignment_image.state_dict())
        best_weights_alignment_text = copy.deepcopy(alignment_text.state_dict())

        train_step = 0
        for epoch in (pbar := trange(self.config["training"]["n_epochs"])):
            alignment_image = alignment_image.to(self.device)
            alignment_text = alignment_text.to(self.device)

            steps, train_loss = self.train(
                epoch=epoch,
                train_step=train_step,
                image_features=layer_image_features_train,
                text_features=layer_text_features_train,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                optimizer=optimizer,
                scheduler=scheduler,
                additional_image_features=layer_additional_image_features,
                additional_text_features=layer_additional_text_features,
                wandb_prefix=f"{layer_comb_str}/",
                text_mask=layer_text_mask_train,
                image_mask=layer_image_mask_train,
            )
            train_step += steps

            with torch.no_grad():
                val_loss = self.validate(
                    epoch=epoch,
                    train_step=train_step,
                    image_features=layer_image_features_val,
                    text_features=layer_text_features_val,
                    alignment_image=alignment_image,
                    alignment_text=alignment_text,
                    wandb_prefix=f"{layer_comb_str}/",
                    text_mask=layer_text_mask_val,
                    image_mask=layer_image_mask_val,
                )
            pbar.set_description(
                f"Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_epoch = epoch
                best_val_loss = val_loss
                best_weights_alignment_image = copy.deepcopy(
                    alignment_image.cpu().state_dict()
                )
                best_weights_alignment_text = copy.deepcopy(
                    alignment_text.cpu().state_dict()
                )

            if self.config["training"]["early_stopping"]:
                early_stopping(val_loss)
                if early_stopping.early_stop:
                    break

        if self.config["training"]["early_stopping"]:
            # load the best model (if using early stopping)
            alignment_image.load_state_dict(best_weights_alignment_image)
            alignment_text.load_state_dict(best_weights_alignment_text)

        # aud_txtfix (3.2): verify the frozen text anchors never moved (spec §3.2).
        if self._frozen_text_anchors_ref is not None:
            assert torch.equal(
                alignment_text.anchors.detach().cpu(), self._frozen_text_anchors_ref
            ), "aud_txtfix: text anchors A_T drifted from A_T0 — they were not frozen"

        # save the alignment
        if self.config["training"]["wandb_watch"]:
            wandb.unwatch(models=[alignment_image, alignment_text])
        layer_name = self.config["training"]["alignment_layer_name"]
        layer_kwargs = self.config["training"]["alignment_layer_kwargs"]
        save_dict = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "train_step": train_step,
            "alignment_text": serialize_alignment_layer(
                alignment_text,
                class_name=layer_name,
                input_dim=text_dim,
                kwargs=layer_kwargs,
                modality="text",
            ),
            "alignment_image": serialize_alignment_layer(
                alignment_image,
                class_name=layer_name,
                input_dim=image_dim,
                kwargs=layer_kwargs,
                modality="image",
            ),
            "optimizer": optimizer.state_dict(),
            "fix_anchors_modality": self.config["training"].get(
                "fix_anchors_modality"
            ),
            "config": self.config,
            "loss": self.loss.state_dict(),
        }
        # seed{random_state} in the dir keeps multi-seed runs of the same config
        # from overwriting each other on disk (the checkpoint also stores the
        # seed inside via save_dict["config"], but the path is what prevents
        # collisions). The "(img, txt)" layer pattern is preserved so eval.py's
        # layer auto-detect regex still matches.
        if self.run_id:
            # Canonical: results/<run_id>/checkpoints/checkpoint-epoch<N>.pth
            # (run_id already encodes the seed; single layer pair per run).
            ckpt_run_dir = self.save_path / self.run_id
        else:
            ckpt_run_dir = (
                self.save_path
                / wandb.run.name
                / f"{layer_comb}_{layer_comb_score:.4f}_seed{self.config['random_state']}"
            )
        save_checkpoint(
            run_dir=ckpt_run_dir,
            save_dict=save_dict,
            epoch=epoch,
        )

        # Evaluation (retrieval + zero-shot) is now a separate stage — see
        # src/eval.py, which loads this checkpoint and runs evaluate_retrieval /
        # evaluate_zero_shot_classification. Training ends at the saved checkpoint.

    @staticmethod
    def _pool_anchor_vecs(feats, idx, mask=None, token_reduce="mean"):
        """Select ``idx`` rows and reduce each to a single ``(D,)`` anchor vector.

        CLS/pooled features (2D, ``(N, D)``) are already per-sample vectors and
        returned as-is. Token features (3D, ``(N, T, D)``) are reduced per row by
        ``token_reduce``:

        - ``"mean"`` (default): mask-aware mean over tokens — the pooled
          embedding ASIF/encoder text uses as an anchor.
        - ``"last"``: the final token ``[:, -1, :]`` — the decoder-LLM sentence
          embedding (``pool_txt="last"``). The tokenizer left-pads (set in
          text_models), so index ``-1`` is the real last token, matching
          FeatureStore's ``"last"`` pooling.

        Pooling is chunked over ``idx`` so a large anchor set never materialises
        the whole ``(K, T, D)`` slice at once (K=82783 token features is ~87 GB);
        each row reduces independently so chunking is numerically identical.
        """
        if feats.dim() == 2:
            return feats[idx].float()  # (K, D) already pooled
        out = []
        CH = 2048
        for s in range(0, len(idx), CH):
            c = idx[s : s + CH]
            sel = feats[c].float()  # (c, T, D)
            if token_reduce == "last":
                out.append(sel[:, -1, :])  # (c, D) final (real) token
            elif mask is not None:
                m = mask[c].float().unsqueeze(-1)  # (c, T, 1)
                out.append((sel * m).sum(dim=1) / m.sum(dim=1).clamp(min=1))
            else:
                out.append(sel.mean(dim=1))  # (c, D)
        return torch.cat(out, dim=0)  # (K, D)

    def _install_one_fixed(self, layer, feats, mask, anchor_idx, *, reduce, mode):
        """Pool anchor vecs for ONE modality, optionally condition (center/whiten),
        and freeze. ``mode="none"`` reproduces the plain ASIF install (pool + set);
        ``center``/``whiten`` fit the transform (same ``reduce``) and install it on
        BOTH the anchors (here) and the layer input (forward) for a consistent space.
        """
        # WIP (anchor_similarity="ip") keeps anchor magnitude |a_k| as signal, so
        # do NOT L2-normalize the installed anchors; cosine normalizes anyway.
        norm = getattr(layer, "anchor_similarity", "cosine") != "ip"
        vecs = self._pool_anchor_vecs(feats, anchor_idx, mask=mask, token_reduce=reduce)
        if mode in ("center", "whiten"):
            mean, W = self._fit_feature_transform(feats, mask, mode, reduce)
            v = vecs.float() - mean
            if W is not None:
                v = v @ W.t()
            layer.set_anchors_from_data(v, normalize=norm)
            layer.set_feature_transform(mean, W)
        else:
            layer.set_anchors_from_data(vecs, normalize=norm)

    def _install_fixed_anchor_set(
        self,
        *,
        alignment_image,
        alignment_text,
        fixed_modalities,
        image_features_train,
        text_features_train,
        text_mask_train,
    ):
        """Install frozen, data-paired anchors (ASIF-style) on ``fixed_modalities``
        (``{"text"}``, ``{"image"}``, or ``{"image","text"}``), each optionally
        conditioned by its own center/whiten transform (``text_feature_transform`` /
        ``image_feature_transform``). Shared by the asymmetric (one frozen, other
        learnable) and symmetric (both frozen = ASIF) paths. anchor-k is a single
        seeded train row (randperm→sort), so image-anchor-k and text-anchor-k are a
        genuine GT pair. With transform=none this reproduces the original ASIF
        install bit-for-bit. Returns ``anchor_idx``.
        """
        K = alignment_image.num_anchors
        n_train = image_features_train.shape[0]
        if K > n_train:
            raise ValueError(
                f"fix_anchors: num_anchors={K} exceeds available train pairs={n_train}"
            )
        g = torch.Generator().manual_seed(int(self.config["random_state"]))
        anchor_idx = torch.randperm(n_train, generator=g)[:K].sort().values
        tcfg, fcfg = self.config["training"], self.config["features"]
        log = []
        if "image" in fixed_modalities:
            imode = tcfg.get("image_feature_transform", "none")
            self._install_one_fixed(
                alignment_image, image_features_train, None, anchor_idx,
                reduce="mean", mode=imode,
            )
            log.append(f"image(tf={imode})")
        if "text" in fixed_modalities:
            tmode = tcfg.get("text_feature_transform", "none")
            if tcfg.get("text_anchor_granularity") == "token":
                # Token-level fixed anchors: sample K random VALID tokens from the
                # whole train token pool (mask-defined), NOT one pooled vector per
                # caption. Matches the ASP granularity (per-token) instead of the
                # sentence (last/mean) granularity. The whiten/center transform is
                # fit on the same per-token distribution. No filtering (punct/
                # function words kept) — minimal granularity-only variant.
                tsel = tcfg.get("text_token_selection", "random")
                self._install_token_fixed(
                    alignment_text, text_features_train, text_mask_train, K,
                    mode=tmode, selection=tsel,
                )
                log.append(f"text(token-level,tf={tmode},sel={tsel})")
            else:
                reduce = "last" if fcfg.get("pool_txt") == "last" else "mean"
                self._install_one_fixed(
                    alignment_text, text_features_train, text_mask_train, anchor_idx,
                    reduce=reduce, mode=tmode,
                )
                log.append(f"text(reduce={reduce},tf={tmode})")
        logger.info(
            f"installed {K} frozen data-paired anchors "
            f"(seed {self.config['random_state']}): {', '.join(log)}"
        )
        return anchor_idx

    def _fit_feature_transform(
        self, feats, mask, mode, token_reduce, n_rows=8000, eps_ratio=1e-2
    ):
        """Fit a center/whiten transform on a train feature/anchor distribution.

        Samples ``n_rows`` captions and reduces each with the SAME per-row
        reduction used to build the anchors (``token_reduce``: last-token for
        decoder LLMs, mask-aware mean for encoders) — so the transform conditions
        the frozen anchors to match the learned-anchor geometry, rather than the
        (different) all-token distribution. Returns ``(mean, W)``:
        ``mode="center"`` -> (mean, None); ``"whiten"`` -> ``mean`` + ZCA matrix
        ``W = U (Λ+εI)^-1/2 Uᵀ`` (ε = eps_ratio·mean eigenvalue). CAP's cosine is
        invariant to PCA-vs-ZCA (orthogonal rotation), so ZCA is used. When the
        anchors later move to token granularity, ``token_reduce`` follows and the
        fit distribution automatically matches the queries too.
        """
        g = torch.Generator().manual_seed(int(self.config["random_state"]) + 12345)
        N = feats.shape[0]
        ridx = torch.randperm(N, generator=g)[: min(n_rows, N)].sort().values
        X = self._pool_anchor_vecs(
            feats, ridx, mask=mask, token_reduce=token_reduce
        )                                             # (r, D) anchor-space vecs
        mean = X.mean(0)
        if mode == "center":
            return mean, None
        Xc = X - mean
        C = (Xc.t() @ Xc) / (Xc.shape[0] - 1)         # (D, D) covariance
        lam, U = torch.linalg.eigh(C)
        eps = eps_ratio * lam.mean()
        W = U @ torch.diag(1.0 / torch.sqrt(lam.clamp(min=0) + eps)) @ U.t()
        return mean, W

    def _sample_token_vecs(self, feats, mask, n, *, seed_offset):
        """Sample ``n`` random VALID tokens from the whole token pool → ``(n, D)``.

        ``feats`` ``(N, T, D)`` token features, ``mask`` ``(N, T)`` (1 = valid).
        The valid ``(row, pos)`` pairs are flattened across all captions and a
        seeded random subset of size ``n`` is drawn — i.e. per-TOKEN sampling,
        not per-caption pooling. No type filtering (punct / function words /
        special tokens all kept; Qwen adds no special tokens anyway). Gathered in
        row-sorted chunks so the mmap is read front-to-back.
        """
        g = torch.Generator().manual_seed(int(self.config["random_state"]) + seed_offset)
        idx2d = mask.bool().nonzero(as_tuple=False)        # (num_valid, 2): row,pos
        pick = torch.randperm(idx2d.shape[0], generator=g)[:n]
        sel = idx2d[pick]
        sel = sel[torch.argsort(sel[:, 0])]                # row-sorted for mmap
        rows, poss = sel[:, 0], sel[:, 1]
        out = torch.empty(len(rows), feats.shape[-1], dtype=torch.float32)
        CH = 2048
        for s in range(0, len(rows), CH):
            r, p = rows[s : s + CH], poss[s : s + CH]
            block = feats[r].float()                       # (c, T, D)
            out[s : s + CH] = block[torch.arange(len(r)), p]
        return out                                         # (n, D)

    def _fit_token_feature_transform(
        self, feats, mask, mode, n_tokens=8000, eps_ratio=1e-2
    ):
        """Fit center/whiten on the per-TOKEN distribution (vs ``_fit_feature_transform``
        which fits on the per-caption anchor-reduction). Used when the fixed text
        anchors are sampled at token granularity, so the transform conditions the
        same space the token queries and token anchors live in. Returns ``(mean, W)``
        (``W=None`` for center); ZCA as in ``_fit_feature_transform``."""
        X = self._sample_token_vecs(feats, mask, n_tokens, seed_offset=12345)
        mean = X.mean(0)
        if mode == "center":
            return mean, None
        Xc = X - mean
        C = (Xc.t() @ Xc) / (Xc.shape[0] - 1)
        lam, U = torch.linalg.eigh(C)
        eps = eps_ratio * lam.mean()
        W = U @ torch.diag(1.0 / torch.sqrt(lam.clamp(min=0) + eps)) @ U.t()
        return mean, W

    @staticmethod
    def _fps(X, K, seed=0):
        """Farthest-point sampling: greedily pick ``K`` of ``X``'s rows that
        maximise the minimum pairwise (Euclidean) distance — real data points
        spread to cover the manifold (vs k-means synthetic centroids). Returns
        ``(K, D)``."""
        n = X.shape[0]
        g = torch.Generator().manual_seed(seed)
        first = int(torch.randint(n, (1,), generator=g).item())
        idx = [first]
        d = torch.cdist(X[first : first + 1], X).squeeze(0)  # (n,)
        for _ in range(min(K, n) - 1):
            j = int(d.argmax())
            idx.append(j)
            d = torch.minimum(d, torch.cdist(X[j : j + 1], X).squeeze(0))
        return X[torch.tensor(idx, device=X.device)]

    def _select_token_anchors(self, feats, mask, K, selection, mean, W, *, n_pool=8000):
        """Build ``K`` fixed token anchors in the (mean/W) transformed space by
        ``selection``. ``random`` draws K tokens directly; ``kmeans``/``fps`` draw a
        larger ``n_pool`` and pick K for coverage (the Stage-0 finding: coverage
        selection matters only AFTER whitening, so selection is done in the
        transformed space). Returns anchors already in the transformed space."""

        def xf(v):
            if mean is not None:
                v = v - mean
            if W is not None:
                v = v @ W.t()
            return v

        if selection == "random":
            return xf(self._sample_token_vecs(feats, mask, K, seed_offset=0))
        pool = xf(self._sample_token_vecs(feats, mask, n_pool, seed_offset=0))  # (n_pool, D)
        seed = int(self.config["random_state"])
        if selection == "kmeans":
            from sklearn.cluster import MiniBatchKMeans

            km = MiniBatchKMeans(
                n_clusters=K, random_state=seed, n_init=3, max_iter=100, batch_size=2048
            )
            km.fit(pool.numpy())
            cen = torch.tensor(km.cluster_centers_, dtype=torch.float32)
            logger.info(f"token anchors: k-means {K} centroids from {pool.shape[0]} pool")
            return cen
        if selection == "fps":
            dev = self.device if torch.cuda.is_available() else "cpu"
            a = self._fps(pool.to(dev), K, seed=seed).cpu()
            logger.info(f"token anchors: FPS {K} points from {pool.shape[0]} pool")
            return a
        raise ValueError(f"unknown text_token_selection: {selection}")

    def _install_token_fixed(self, layer, feats, mask, K, *, mode, selection="random"):
        """Install ``K`` token-level fixed anchors on ``layer``, optionally conditioned
        (center/whiten) in the per-token space, then freeze. ``selection`` picks HOW
        the K anchors are chosen from the token pool: ``random`` | ``kmeans`` | ``fps``
        (kmeans/fps operate in the transformed space for coverage). Token analogue of
        ``_install_one_fixed`` (which pools one vec per caption)."""
        norm = getattr(layer, "anchor_similarity", "cosine") != "ip"
        mean, W = (None, None)
        if mode in ("center", "whiten"):
            mean, W = self._fit_token_feature_transform(feats, mask, mode)
        v = self._select_token_anchors(feats, mask, K, selection, mean, W)
        layer.set_anchors_from_data(v, normalize=norm)
        if mean is not None:
            layer.set_feature_transform(mean, W)

    def _install_and_checkpoint_fixed_anchors(
        self,
        *,
        alignment_image,
        alignment_text,
        image_features_train,
        text_features_train,
        text_mask_train,
        image_features_val,
        text_features_val,
        text_mask_val,
        layer_comb,
        layer_comb_score,
        layer_comb_str,
        image_dim,
        text_dim,
    ):
        """fit phase D for the ASIF-style fixed-anchor baseline (no training).

        Installs frozen anchors sampled from ground-truth pairs — image-anchor-k
        and text-anchor-k are the SAME train row, exactly as in ASIF (the anchor
        correspondence is GIVEN by the data instead of LEARNED). Sampling is a
        plain random subset of the paired rows, matching ASIF's default recipe;
        the anchor-set size ``num_anchors`` (and optional ``topk`` / exponent on
        the layer) are what vary across the fixed-anchor experiment tiers. Logs
        one reference val pass and writes a normal-format checkpoint — there is
        no optimisation (projection-free + frozen anchors ⇒ no trainable params).
        """
        # Install BOTH modalities frozen (ASIF) via the shared helper — same seeded
        # sampling + pooling as the asymmetric path; with transform=none this is
        # bit-identical to the original ASIF install. Each modality may also be
        # conditioned (center/whiten) for the de-anisotropised both-fixed variant.
        anchor_idx = self._install_fixed_anchor_set(
            alignment_image=alignment_image,
            alignment_text=alignment_text,
            fixed_modalities={"image", "text"},
            image_features_train=image_features_train,
            text_features_train=text_features_train,
            text_mask_train=text_mask_train,
        )

        # One validation pass for a reference score (no gradient, no training).
        alignment_image = alignment_image.to(self.device)
        alignment_text = alignment_text.to(self.device)
        with torch.no_grad():
            val_loss = self.validate(
                epoch=0,
                train_step=0,
                image_features=image_features_val,
                text_features=text_features_val,
                alignment_image=alignment_image,
                alignment_text=alignment_text,
                wandb_prefix=f"{layer_comb_str}/",
                text_mask=text_mask_val,
            )
        logger.info(f"fix_anchors: fixed-anchor reference val loss = {val_loss:.4f}")

        layer_name = self.config["training"]["alignment_layer_name"]
        layer_kwargs = self.config["training"]["alignment_layer_kwargs"]
        save_dict = {
            "epoch": 0,
            "best_epoch": 0,
            "train_step": 0,
            "fix_anchors": True,
            "anchor_indices": anchor_idx.tolist(),
            "alignment_text": serialize_alignment_layer(
                alignment_text,
                class_name=layer_name,
                input_dim=text_dim,
                kwargs=layer_kwargs,
                modality="text",
            ),
            "alignment_image": serialize_alignment_layer(
                alignment_image,
                class_name=layer_name,
                input_dim=image_dim,
                kwargs=layer_kwargs,
                modality="image",
            ),
            "config": self.config,
            "loss": self.loss.state_dict(),
        }
        save_checkpoint(
            run_dir=self.save_path
            / wandb.run.name
            / f"{layer_comb}_{layer_comb_score:.4f}_seed{self.config['random_state']}",
            save_dict=save_dict,
            epoch=0,
        )

    def _cov_penalty(self, alignment_text):
        """§3.3c aud_txtcov keep-penalty from the LIVE (normalized) text anchors vs A_T0.

        L_keep = mean_k (â_k - â_k0)ᵀ Σ_T (â_k - â_k0) = mean squared change in the
        COCO-token↔anchor cosine; split into common-shift (μ̂μ̂ᵀ) + per-token (rest).
        Returns scaled ``penalty = λ·L_keep/δ²`` plus parts, or None when not aud_txtcov.
        """
        c = self._cov_reg
        if c is None:
            return None
        ah = F.normalize(alignment_text.anchors, dim=-1)
        diff = ah - c["ref"]
        lkeep = (diff @ c["Sigma"] * diff).sum(-1).mean()
        common = ((diff @ c["mu"]) ** 2).mean()
        d2 = c["delta"] ** 2
        # actual_ratio = √L_keep / σ = the real cosine-change magnitude in σ units
        # (the penalty is soft, so this can exceed the configured ratio). Target ≤ 0.3,
        # which is L_keep/δ² ≤ (0.3/ratio)² (= 2.25 at ratio 0.2).
        actual_ratio = (lkeep.clamp(min=0).sqrt()) / c["sigma"]
        return {
            "lkeep": lkeep, "common": common, "pertoken": lkeep - common,
            "penalty": c["lam"] * lkeep / d2,
            "lkeep_over_d2": lkeep / d2, "common_over_d2": common / d2,
            "pertoken_over_d2": (lkeep - common) / d2, "actual_ratio": actual_ratio,
        }

    def train(
        self,
        epoch: int,
        train_step: int,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        alignment_image: torch.nn.Module,
        alignment_text: torch.nn.Module,
        optimizer,
        scheduler=None,
        additional_image_features: Optional[torch.Tensor] = None,
        additional_text_features: Optional[torch.Tensor] = None,
        wandb_prefix: str = "",
        text_mask: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
    ):
        num_samples = image_features.shape[0]

        # Shuffle by permuting INDICES, not the data. The old code did
        # `image_features = image_features[randperm]`, copying the entire
        # (N, T, D) tensor every epoch (tens of GB in token mode). Instead keep
        # `perm` and gather each batch's rows on the fly: identical batch
        # composition and randperm draw order, but no full-tensor copy.
        perm = torch.randperm(num_samples)

        # NOTE: ablation from reviewers (fixed set for R_S). randperm drawn right
        # after the main one (draw order preserved). perm[...] maps these
        # positions into the shuffled order the old code indexed.
        random_sequence_fixed = torch.randperm(num_samples)[: self.train_batch_size]
        image_features_fixed = image_features[perm[random_sequence_fixed]]
        text_features_fixed = text_features[perm[random_sequence_fixed]]

        # in order to efficiently loop over the splits we use splits and modulo
        if additional_image_features is not None:
            random_sequence = torch.randperm(additional_image_features.shape[0])
            additional_image_features = additional_image_features[random_sequence]
            additional_image_features = torch.split(
                additional_image_features, self.train_batch_size, dim=0
            )
        if additional_text_features is not None:
            random_sequence = torch.randperm(additional_text_features.shape[0])
            additional_text_features = additional_text_features[random_sequence]
            additional_text_features = torch.split(
                additional_text_features, self.train_batch_size, dim=0
            )

        alignment_image.train()
        alignment_text.train()

        l_aligned_image_feats = []
        l_aligned_text_feats = []

        # FuseMix setup
        mixup_alpha = self.config["training"].get("mixup_alpha", 0.0)
        # mixup pairs each sample with the one batch_size//2 ahead in the shuffle
        # order; roll perm (cheap (N,) int) instead of rolling the data tensor.
        perm_rolled = (
            torch.roll(perm, shifts=self.train_batch_size // 2)
            if mixup_alpha > 0.0
            else None
        )

        # Opt-in gradient checkpointing: recompute the alignment forwards in
        # backward instead of holding their (B,T,K) CAP activations, trading
        # ~+30-40% step time for a large drop in peak VRAM. Off by default
        # (faster); enable via training.grad_checkpoint for memory-bound runs
        # (e.g. PAL k=1024 token @ batch 4096 on a 48 GiB card). Applied at the
        # call site only, so params / output / checkpoint format are unchanged.
        use_grad_ckpt = self.config["training"].get("grad_checkpoint", False)

        loss_metric = torchmetrics.MeanMetric().to(self.device)
        for i in range(0, num_samples, self.train_batch_size):
            end_i = i + self.train_batch_size
            if end_i > num_samples and mixup_alpha > 0.0:
                continue  # Skip last batch if it's not full, to simplify mixup

            idx = perm[i:end_i]
            image_feats = image_features[idx].float().to(self.device)
            text_feats = text_features[idx].float().to(self.device)

            if self.config["training"].get("fixed_structure", False):
                image_features_fixed = image_features_fixed.float().to(self.device)
                text_features_fixed = text_features_fixed.float().to(self.device)

            if mixup_alpha > 0.0:
                # Gather the rolled-perm rows — same pairing as rolling the old
                # shuffled tensor, without copying it.
                idx2 = perm_rolled[i:end_i]
                image_feats2 = image_features[idx2].float().to(self.device)
                text_feats2 = text_features[idx2].float().to(self.device)
                # Apply Mixup
                # Sample a single interpolation coefficient
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                # Create the augmented features by interpolating between the two batches
                image_feats = lam * image_feats + (1 - lam) * image_feats2
                text_feats = lam * text_feats + (1 - lam) * text_feats2

            # step scheduler of the loss function
            self.loss.step()

            # zero out the gradients
            optimizer.zero_grad()

            # forward pass through alignment layers. forward(z, mask=None) is
            # uniform across layers, so the call is the same in both modes — the
            # mask is simply None when there are no token features (CLS mode).
            text_mask_batch = (
                text_mask[idx].to(self.device) if text_mask is not None else None
            )
            image_mask_batch = (
                image_mask[idx].to(self.device) if image_mask is not None else None
            )
            if use_grad_ckpt:
                # use_reentrant=False so checkpointing works even though the
                # frozen feature inputs don't require grad (only params do).
                aligned_image_feats = checkpoint(
                    alignment_image, image_feats, image_mask_batch, use_reentrant=False
                )
                aligned_text_feats = checkpoint(
                    alignment_text, text_feats, text_mask_batch, use_reentrant=False
                )
            else:
                aligned_image_feats = alignment_image(image_feats, mask=image_mask_batch)
                aligned_text_feats = alignment_text(text_feats, mask=text_mask_batch)

            # additional unimodal data
            loss_kwargs = {}
            if additional_image_features is not None:
                N_splits_img = len(additional_image_features)
                add_image_feats = additional_image_features[i % N_splits_img]
                add_image_feats = add_image_feats.float().to(self.device)
                add_aligned_image_feats = alignment_image(add_image_feats)
                loss_kwargs["add_image_features"] = (
                    add_image_feats,
                    add_aligned_image_feats,
                )

            if additional_text_features is not None:
                N_splits_txt = len(additional_text_features)
                add_text_feats = additional_text_features[i % N_splits_txt]
                add_text_feats = add_text_feats.float().to(self.device)
                add_aligned_text_feats = alignment_text(add_text_feats)
                loss_kwargs["add_text_features"] = (
                    add_text_feats,
                    add_aligned_text_feats,
                )

            if self.config["training"].get("fixed_structure", False):
                # hack to do what they want
                self.loss.structure_use_only_unimodal = True
                aligned_image_features_fixed = alignment_image(image_features_fixed)
                aligned_text_features_fixed = alignment_text(text_features_fixed)
                loss_kwargs["add_image_features"] = (
                    image_features_fixed,
                    aligned_image_features_fixed,
                )
                loss_kwargs["add_text_features"] = (
                    text_features_fixed,
                    aligned_text_features_fixed,
                )

            # Pool the 2D "original" for structure_reg only when it is actually
            # used AND the input is 3D tokens — each layer decides how (via
            # reduce_for_structure_reg; layers without it raise). CLS features are
            # already 2D, so they pass through unchanged.
            if self.loss.use_structure_reg and image_feats.dim() != 2:
                img_orig_for_loss = alignment_image.reduce_for_structure_reg(image_feats)
                txt_orig_for_loss = alignment_text.reduce_for_structure_reg(text_feats)
            else:
                img_orig_for_loss = image_feats
                txt_orig_for_loss = text_feats

            # backward pass with loss
            loss_extra = {}
            if hasattr(self.loss, "logit_scale"):
                loss_extra["logit_scale"] = self.loss.logit_scale
                loss_extra["logit_bias"] = self.loss.logit_bias
            loss_dict = self.loss(
                image_embeddings_aligned=aligned_image_feats,
                text_embeddings_aligned=aligned_text_feats,
                image_embeddings_original=img_orig_for_loss,
                text_embeddings_original=txt_orig_for_loss,
                **loss_extra,
                **loss_kwargs,
            )
            loss = loss_dict["overall_loss"]
            _pen = self._cov_penalty(alignment_text)   # §3.3c: None unless aud_txtcov
            if _pen is not None:
                loss = loss + _pen["penalty"]
            loss_metric.update(loss, weight=image_feats.size(0))
            loss.backward()
            clip_grad = self.config["training"]["clip_grad"]
            if clip_grad:
                _ = clip_gradients(alignment_image, clip_grad)
                _ = clip_gradients(alignment_text, clip_grad)
            optimizer.step()
            if hasattr(self.loss, "logit_scale"):
                with torch.no_grad():
                    self.loss.logit_scale.clamp_(0, math.log(100))
            if scheduler is not None:
                scheduler.step()

            # §3.3c 200-step gate: the keep-penalty is soft, so if the anchors blow past
            # the tolerance this early (L_keep/δ² > 6) the audio loss is overpowering it.
            # Stop + report so λ can be raised (δ stays). Report-only at step 200 otherwise.
            if self._cov_reg is not None:
                self._cov_step = getattr(self, "_cov_step", 0) + 1
                if self._cov_step == 200:
                    g = self._cov_penalty(alignment_text)
                    logger.info(
                        f"[3.3c step 200] L_keep/δ²={g['lkeep_over_d2'].item():.3f} "
                        f"actual_ratio={g['actual_ratio'].item():.3f} "
                        f"common/δ²={g['common_over_d2'].item():.3f} "
                        f"pertoken/δ²={g['pertoken_over_d2'].item():.3f}"
                    )
                    if g["lkeep_over_d2"].item() > 6.0:
                        raise RuntimeError(
                            f"3.3c 200-step gate: L_keep/δ²={g['lkeep_over_d2'].item():.2f} > 6 "
                            f"— audio loss overpowers the keep-penalty at δ=ratio·σ. Stopping; "
                            f"keep δ (ratio) and raise λ via training.text_anchor_reg_lambda."
                        )

            # speeds up the training by only adding if we have yet to fill up the buffer
            if len(l_aligned_image_feats) * self.train_batch_size < 10_000:
                l_aligned_image_feats.append(aligned_image_feats.detach().cpu())
                l_aligned_text_feats.append(aligned_text_feats.detach().cpu())

            loss_dict = {f"{wandb_prefix}{k}": v for k, v in loss_dict.items()}
            log_dict = loss_dict | {
                f"{wandb_prefix}learning_rate": optimizer.param_groups[0]["lr"],
                f"{wandb_prefix}weight_decay": optimizer.param_groups[0][
                    "weight_decay"
                ],
                f"{wandb_prefix}structure_lambda": self.loss.structure_lambda,
                f"{wandb_prefix}train_loss": loss,
                "counters/epoch": epoch,
                "counters/train_step": train_step + i,
            }
            if self.wandb_logging:
                wandb.log(log_dict)

        log_dict = {
            f"{wandb_prefix}train_loss_avg": loss_metric.compute().item(),
            "counters/epoch": epoch,
            "counters/train_step": train_step + i,
        }
        if (
            self.config["training"].get("log_structural_preservation", False)
            or self.config["training"].get("log_repr_similarity", False)
            or (self.config["training"]["embedding_visualization"] and epoch % self.config["training"]["embedding_visualization"] == 0)
        ):
            l_aligned_image_feats = torch.cat(l_aligned_image_feats).cpu()
            l_aligned_text_feats = torch.cat(l_aligned_text_feats).cpu()
        if self.config["training"].get("log_structural_preservation", False):
            n_samples = self.config["layer_selection"]["n_samples"]
            # l_aligned_* were appended in shuffle (perm) order; gather the
            # originals the same way so X/Z stay row-aligned.
            sel = perm[:n_samples]
            for mod, original, aligned in [
                ("image", image_features[sel], l_aligned_image_feats),
                ("text", text_features[sel], l_aligned_text_feats),
            ]:
                for k in self.config["training"].get(
                    "structural_preservation_k", [100]
                ):
                    tw = trustworthiness(
                        X=original[:n_samples].float().to(self.device),
                        Z=aligned[:n_samples].float().to(self.device),
                        k=k,
                        use_approx=True,
                    )
                    cont = continuity(
                        X=original[:n_samples].float().to(self.device),
                        Z=aligned[:n_samples].float().to(self.device),
                        k=k,
                        use_approx=True,
                    )
                    log_dict[f"{wandb_prefix}trustworthiness@{k}_{mod}_train"] = tw
                    log_dict[f"{wandb_prefix}continuity@{k}_{mod}_train"] = cont
        if self.config["training"].get("log_repr_similarity", False):
            n_samples = self.config["layer_selection"]["n_samples"]
            # x_feats gathered in perm order to match y_feats (l_aligned_*,
            # appended in shuffle order).
            alignment_score_img, _, _ = compute_score(
                x_feats=image_features[perm[:n_samples]].float().to(self.device),
                y_feats=l_aligned_image_feats[:n_samples].float().to(self.device),
                metric=self.config["layer_selection"]["metric"],
                show_progress=False,
                **self.config["layer_selection"].get("metric_kwargs", {}),
            )
            alignment_score_txt, _, _ = compute_score(
                x_feats=text_features[perm[:n_samples]].float().to(self.device),
                y_feats=l_aligned_text_feats[:n_samples].float().to(self.device),
                metric=self.config["layer_selection"]["metric"],
                show_progress=False,
                **self.config["layer_selection"].get("metric_kwargs", {}),
            )
            log_dict[
                f"{wandb_prefix}{self.config['layer_selection']['metric']}_image_train"
            ] = alignment_score_img
            log_dict[
                f"{wandb_prefix}{self.config['layer_selection']['metric']}_text_train"
            ] = alignment_score_txt
        if self.config["training"]["embedding_visualization"] and epoch % self.config["training"]["embedding_visualization"] == 0:
            l_aligned_feats = torch.cat([l_aligned_image_feats, l_aligned_text_feats])
            l_aligned_targets = np.ones((len(l_aligned_feats),))
            l_aligned_targets[: len(l_aligned_image_feats)] = 0
            label_dict = {0: "images", 1: "texts"}

            fig_emb = embedding_plot(
                X=l_aligned_feats.numpy(),
                y=l_aligned_targets,
                label_dict=label_dict,
                return_figure=True,
            )
            log_dict[f"{wandb_prefix}train_aligned_emb"] = wandb.Image(fig_emb)
            log_dict[f"{wandb_prefix}train_modality_gap"] = (
                l_aligned_image_feats.mean(dim=0) - l_aligned_text_feats.mean(dim=0)
            ).norm(p=2)
            plt.close(fig_emb)
            plt.close("all")

        if self.wandb_logging:
            wandb.log(log_dict)
        del log_dict

        return i, loss_metric.compute().item()

    def validate(
        self,
        epoch: int,
        train_step: int,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        alignment_image: torch.nn.Module,
        alignment_text: torch.nn.Module,
        wandb_prefix: str = "",
        text_mask: Optional[torch.Tensor] = None,
        image_mask: Optional[torch.Tensor] = None,
    ):
        num_samples = image_features.shape[0]

        alignment_image.eval()
        alignment_text.eval()

        l_aligned_image_feats = []
        l_aligned_text_feats = []

        loss_metric_val = torchmetrics.MeanMetric().to(self.device)
        for i in range(0, num_samples, self.train_batch_size):
            image_feats = image_features[i : i + self.train_batch_size]
            text_feats = text_features[i : i + self.train_batch_size]
            image_feats = image_feats.float().cuda()
            text_feats = text_feats.float().cuda()

            image_mask_batch = (
                image_mask[i : i + self.train_batch_size].to(self.device)
                if image_mask is not None
                else None
            )
            aligned_image_feats = alignment_image(image_feats, mask=image_mask_batch)
            text_mask_batch = (
                text_mask[i : i + self.train_batch_size].to(self.device)
                if text_mask is not None
                else None
            )
            aligned_text_feats = alignment_text(text_feats, mask=text_mask_batch)

            val_loss_extra = {}
            if hasattr(self.loss, "logit_scale"):
                val_loss_extra["logit_scale"] = self.loss.logit_scale
                val_loss_extra["logit_bias"] = self.loss.logit_bias
            # Same original-pooling rule as train() (3D + structure_reg active);
            # val_loss isn't backpropagated (no_grad), this only keeps its
            # definition identical to train's.
            if self.loss.use_structure_reg and image_feats.dim() != 2:
                img_orig_for_loss = alignment_image.reduce_for_structure_reg(image_feats)
                txt_orig_for_loss = alignment_text.reduce_for_structure_reg(text_feats)
            else:
                img_orig_for_loss = image_feats
                txt_orig_for_loss = text_feats
            loss_dict = self.loss(
                image_embeddings_aligned=aligned_image_feats,
                text_embeddings_aligned=aligned_text_feats,
                image_embeddings_original=img_orig_for_loss,
                text_embeddings_original=txt_orig_for_loss,
                **val_loss_extra,
            )
            # compute the median cosine similarity
            cos = torch.nn.functional.cosine_similarity(
                aligned_image_feats, aligned_text_feats, dim=-1
            )
            median_cos = cos.median().item()
            loss = loss_dict["overall_loss"]
            loss_metric_val.update(loss, weight=image_feats.size(0))
            loss_dict = {f"{wandb_prefix}val_{k}": v for k, v in loss_dict.items()}
            loss_dict[f"{wandb_prefix}val_median_cos"] = median_cos
            log_dict = loss_dict | {
                "counters/epoch": epoch,
                "counters/train_step": train_step + i,
            }
            if self.wandb_logging:
                wandb.log(log_dict)

            # speeds up the training by only adding if we have yet to fill up the buffer
            if len(l_aligned_image_feats) * self.train_batch_size < 10_000:
                l_aligned_image_feats.append(aligned_image_feats.cpu())
                l_aligned_text_feats.append(aligned_text_feats.cpu())

        log_dict = {
            f"{wandb_prefix}val_loss_avg": loss_metric_val.compute().item(),
            "counters/epoch": epoch,
            "counters/train_step": train_step,
        }

        if (
            self.config["training"].get("log_repr_similarity", False)
            or self.config["training"].get("log_structural_preservation", False)
            or (self.config["training"]["embedding_visualization"] and epoch % self.config["training"]["embedding_visualization"] == 0)
        ):
            l_aligned_image_feats = torch.cat(l_aligned_image_feats).cpu()
            l_aligned_text_feats = torch.cat(l_aligned_text_feats).cpu()
        if self.config["training"].get("log_structural_preservation", False):
            n_samples = self.config["layer_selection"]["n_samples"]
            for mod, original, aligned in [
                ("image", image_features, l_aligned_image_feats),
                ("text", text_features, l_aligned_text_feats),
            ]:
                for k in self.config["training"].get(
                    "structural_preservation_k", [100]
                ):
                    tw = trustworthiness(
                        X=original[:n_samples].float().to(self.device),
                        Z=aligned[:n_samples].float().to(self.device),
                        k=k,
                        use_approx=True,
                    )
                    cont = continuity(
                        X=original[:n_samples].float().to(self.device),
                        Z=aligned[:n_samples].float().to(self.device),
                        k=k,
                        use_approx=True,
                    )
                    log_dict[f"{wandb_prefix}trustworthiness@{k}_{mod}_val"] = tw
                    log_dict[f"{wandb_prefix}continuity@{k}_{mod}_val"] = cont
        if self.config["training"].get("log_repr_similarity", False):
            n_samples = self.config["layer_selection"]["n_samples"]
            alignment_score_img, _, _ = compute_score(
                x_feats=image_features[:n_samples].float().to(self.device),
                y_feats=l_aligned_image_feats[:n_samples].float().to(self.device),
                metric=self.config["layer_selection"]["metric"],
                show_progress=False,
                **self.config["layer_selection"].get("metric_kwargs", {}),
            )
            alignment_score_txt, _, _ = compute_score(
                x_feats=text_features[:n_samples].float().to(self.device),
                y_feats=l_aligned_text_feats[:n_samples].float().to(self.device),
                metric=self.config["layer_selection"]["metric"],
                show_progress=False,
                **self.config["layer_selection"].get("metric_kwargs", {}),
            )
            log_dict[
                f"{wandb_prefix}{self.config['layer_selection']['metric']}_image_val"
            ] = alignment_score_img
            log_dict[
                f"{wandb_prefix}{self.config['layer_selection']['metric']}_text_val"
            ] = alignment_score_txt
        if self.config["training"]["embedding_visualization"] and epoch % self.config["training"]["embedding_visualization"] == 0:
            l_aligned_feats = torch.cat([l_aligned_image_feats, l_aligned_text_feats])
            l_aligned_targets = np.ones((len(l_aligned_feats),))
            l_aligned_targets[: len(l_aligned_image_feats)] = 0
            label_dict = {0: "images", 1: "texts"}

            fig_emb = embedding_plot(
                X=l_aligned_feats.numpy(),
                y=l_aligned_targets,
                label_dict=label_dict,
                return_figure=True,
            )
            log_dict[f"{wandb_prefix}val_aligned_emb"] = wandb.Image(fig_emb)
            log_dict[f"{wandb_prefix}val_modality_gap"] = (
                l_aligned_image_feats.mean(dim=0) - l_aligned_text_feats.mean(dim=0)
            ).norm(p=2)
            plt.close(fig_emb)
            plt.close("all")

        if self.wandb_logging:
            wandb.log(log_dict)
        del log_dict

        val_infonce = loss_metric_val.compute().item()
        # §3.3c: early-stop on (audio val InfoNCE + keep-penalty), but log both parts
        # and the L_keep/δ² split (report-only — never a hard stop). Non-aud_txtcov
        # runs return the plain InfoNCE val loss, unchanged.
        _pen = self._cov_penalty(alignment_text)
        if _pen is None:
            return val_infonce
        logger.info(
            f"[3.3c val epoch {epoch}] audio_InfoNCE={val_infonce:.4f} "
            f"penalty={_pen['penalty'].item():.4f} "
            f"L_keep/δ²={_pen['lkeep_over_d2'].item():.3f} "
            f"actual_ratio=√Lk/σ={_pen['actual_ratio'].item():.3f} (target ≤ 0.3) "
            f"common/δ²={_pen['common_over_d2'].item():.3f} "
            f"pertoken/δ²={_pen['pertoken_over_d2'].item():.3f}"
        )
        return val_infonce + _pen["penalty"].item()

    def evaluate_zero_shot_classification(
        self,
        epoch: int,
        train_step: int,
        alignment_image: torch.nn.Module,
        alignment_text: torch.nn.Module,
        alignment_layer_combination: Tuple[int, int],
        alignment_layer_combination_str: str,
        additional_result_dict: Dict[str, str],
    ):
        result_dict = additional_result_dict.copy()
        image_layer_idx, text_layer_idx = alignment_layer_combination
        if self.eval_zero_shot_datasets is None:
            return

        # move the layers and set evaluation mode
        alignment_image.eval()
        alignment_text.eval()

        alignment_image = alignment_image.to(self.device)
        alignment_text = alignment_text.to(self.device)

        vision_model, image_transform = self.get_lvm(lvm_model_name=self.lvm_model_name)
        language_model, tokenizer = self.get_llm(llm_model_name=self.llm_model_name)

        # Token-level zero-shot is opt-in and only meaningful when the
        # alignment layers are token-aware (i.e. training.token_level=true).
        token_level_zero_shot = FeatureSpec.for_zero_shot(
            self.config, "text"
        ).token_level

        for eval_dataset_name, e_dataset in self.eval_zero_shot_datasets:
            set_transform_dataset(
                dataset=e_dataset,
                image_transform=image_transform,
            )

            # Token-mode image cache is (N, T, D) at the selected layer with a
            # -zs tag; CLS mode is the pooled (N, D) cache. cache_suffix yields
            # both from the spec (zs tag only in the token-zs path).
            img_spec = FeatureSpec.for_zero_shot(
                self.config, "image", layer_index=image_layer_idx
            )
            save_path_vision = FeatureStore.cache_path(
                m_name=self.lvm_model_name,
                d_name=eval_dataset_name,
                save_path=self.save_path,
                suffix=img_spec.cache_suffix("eval", zs=img_spec.token_level),
            )
            save_path_language = FeatureStore.cache_path(
                m_name=self.llm_model_name,
                d_name=eval_dataset_name,
                save_path=self.save_path,
                suffix=f"eval-{self.config['features']['pool_txt']}",
            )

            _zs_name = eval_dataset_name.lower()
            # Opt-in synonym ensembling: pass every (synonym) as its own classname
            # to build one prototype each, then average the synonyms within each
            # class below. Falls back to the single class name from
            # DATASETS_TO_CLASSES (original behaviour) when disabled/unavailable.
            _use_syn = (
                self.config["evaluation"].get("use_synonyms", False)
                and _zs_name in DATASETS_TO_SYNONYMS
            )
            # dataset_classes stays the TRUE class list (used downstream for the
            # metric num_classes, per-class logging, plot labels). Only the names
            # fed to the text encoder are synonym-expanded.
            dataset_classes = DATASETS_TO_CLASSES[_zs_name]
            if _use_syn:
                _syn_groups = DATASETS_TO_SYNONYMS[_zs_name]
                _build_classnames = [s for grp in _syn_groups for s in grp]
                _group_sizes = [len(grp) for grp in _syn_groups]
            else:
                _build_classnames = dataset_classes
            zero_shot_classifier = build_zero_shot_classifier(
                language_model=language_model,
                alignment_layer=alignment_text,
                tokenizer=tokenizer,
                dataset=e_dataset,
                layer_index=text_layer_idx,
                classnames=_build_classnames,
                templates=(
                    DATASETS_TO_TEMPLATES[_zs_name]
                    if self.config["evaluation"]["use_extended_prompts"]
                    else SIMPLE_PROMPT_TEMPLATE
                ),
                num_classes_per_batch=self.config["evaluation"][
                    "num_classes_per_batch"
                ],
                device=self.device,
                pool_txt=self.config["features"]["pool_txt"],
                # synonym-expanded text features must not reuse the single-name cache
                save_path=(None if _use_syn else save_path_language),
                sample_by_sample_embedding=self.config["evaluation"][
                    "sample_by_sample_embedding"
                ],
                token_level=token_level_zero_shot,
            )
            if _use_syn:
                # (num_synonyms, D) -> average synonyms within each class ->
                # (num_classes, D), renormalised so each class anchor is unit-norm.
                _merged, _i = [], 0
                for _s in _group_sizes:
                    _p = zero_shot_classifier[_i:_i + _s].mean(dim=0)
                    _p = _p / _p.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
                    _merged.append(_p)
                    _i += _s
                zero_shot_classifier = torch.stack(_merged, dim=0)
            # we move it to the cpu since in the loop we move chunks back
            # (used to optimize memory for big models)
            zero_shot_classifier = zero_shot_classifier.float().cpu()

            eval_loader = DataLoader(
                e_dataset,
                batch_size=self.eval_batch_size,
                num_workers=self.config["evaluation"]["num_workers"],
                drop_last=False,
                shuffle=False,
                pin_memory=False,
            )

            if save_path_vision is not None and save_path_vision.exists():
                cached = True
                feature_dataset = FeatureDataset(
                    feature_file=save_path_vision,
                    feature_name="features",
                    target_name="targets",
                )
                feature_loader = DataLoader(
                    feature_dataset,
                    batch_size=self.eval_batch_size,
                    num_workers=self.config["evaluation"]["num_workers"],
                    drop_last=False,
                    shuffle=False,
                    pin_memory=False,
                )
            else:
                cached = False
                lvm_feats = []

            i = 0
            all_targets = []

            metrics_kwargs = {"task": "multiclass", "num_classes": len(dataset_classes)}
            metrics_dict = {
                "top1_acc_micro": torchmetrics.classification.Accuracy(
                    top_k=1,
                    average="micro",
                    **metrics_kwargs,
                ),
                "top1_acc_macro": torchmetrics.classification.Accuracy(
                    top_k=1,
                    average="macro",
                    **metrics_kwargs,
                ),
                "top1_f1_micro": torchmetrics.classification.F1Score(
                    top_k=1,
                    average="micro",
                    **metrics_kwargs,
                ),
                "top1_f1_macro": torchmetrics.classification.F1Score(
                    top_k=1,
                    average="macro",
                    **metrics_kwargs,
                ),
                "top1_f1_weighted": torchmetrics.classification.F1Score(
                    top_k=1,
                    average="weighted",
                    **metrics_kwargs,
                ),
                "top1_f1_per_class": torchmetrics.classification.F1Score(
                    top_k=1,
                    average="none",
                    **metrics_kwargs,
                ),
                "confusion_matrix": torchmetrics.ConfusionMatrix(
                    **metrics_kwargs,
                ),
            }
            if len(dataset_classes) >= 5:
                metrics_dict = metrics_dict | {
                    "top5_acc_micro": torchmetrics.classification.Accuracy(
                        top_k=5,
                        average="micro",
                        **metrics_kwargs,
                    ),
                    "top5_acc_macro": torchmetrics.classification.Accuracy(
                        top_k=5,
                        average="macro",
                        **metrics_kwargs,
                    ),
                }

            l_original_image_feats = []
            l_aligned_image_feats = []
            for batch in tqdm(
                feature_loader if cached else eval_loader,
                total=len(eval_loader),
                desc=eval_dataset_name,
                file=sys.stdout,
            ):
                if cached:
                    lvm_output, target = batch
                    lvm_output = lvm_output.to(self.device)
                else:
                    if len(batch) == 2:
                        images, target = batch
                    elif len(batch) == 3:
                        images, _, target = batch
                    else:
                        raise ValueError(f"Unknown length of batch: {len(batch)}")

                    images = images.to(self.device, non_blocking=True).float()
                    lvm_output = vision_model(images)
                    if token_level_zero_shot:
                        # Token-mode: keep the full token sequence for the
                        # selected layer instead of CLS-slicing all layers.
                        # vision_model is a feature_extractor whose dict
                        # values are layer outputs in block order.
                        layer_outputs = list(lvm_output.values())
                        lvm_output = layer_outputs[image_layer_idx]  # (B, T, D)
                    elif self.config["features"]["pool_img"] == "cls":
                        # extract the class token for all layers
                        lvm_output = [v[:, 0, :] for v in lvm_output.values()]
                        lvm_output = torch.stack(lvm_output).permute(1, 0, 2)
                    else:
                        raise NotImplementedError(
                            f"unknown pooling {self.config['features']['pool_img']}"
                        )
                    lvm_feats.append(lvm_output.cpu())

                if token_level_zero_shot:
                    # cached path returns the layer-pinned (B, T, D) tensor
                    # already; on-the-fly path produced the same shape above.
                    image_feats = lvm_output.float()
                else:
                    # legacy CLS path: cached returns (B, L, D), on-the-fly
                    # returns (B, L, D); slice the layer.
                    image_feats = lvm_output[:, image_layer_idx, :].float()
                l_original_image_feats.append(image_feats.cpu())

                aligned = alignment_image(image_feats)
                aligned = safe_normalize(aligned, p=2, dim=-1)
                l_aligned_image_feats.append(aligned.cpu())

                # compute the logits by measuring the similarity
                logits = 100.0 * chunked_logits(
                    aligned,
                    zero_shot_classifier,
                    device=self.device,
                )
                all_targets.append(target.detach().cpu().numpy())
                for m in metrics_dict.values():
                    m.update(logits.cpu(), target.cpu())
                i += self.eval_batch_size

            if (
                not cached
                and save_path_vision is not None
                and not save_path_vision.exists()
            ):
                lvm_feats = torch.cat(lvm_feats).cpu()
                save_path_vision.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"features": lvm_feats, "targets": np.concatenate(all_targets)}
                    | get_meta_dict(e_dataset),
                    save_path_vision,
                )
                logger.debug(f"Saved eval features to: {save_path_vision}")

            if self.config["evaluation"].get("log_structural_preservation", False):
                n_samples = self.config["layer_selection"]["n_samples"]
                l_original_image_feats = torch.cat(l_original_image_feats).cpu()
                l_aligned_image_feats = torch.cat(l_aligned_image_feats).cpu()
                for mod, original, aligned in [
                    ("image", l_original_image_feats, l_aligned_image_feats),
                ]:
                    for k in self.config["evaluation"].get(
                        "structural_preservation_k", [100]
                    ):
                        tw = trustworthiness(
                            X=original[:n_samples].float().to(self.device),
                            Z=aligned[:n_samples].float().to(self.device),
                            k=k,
                            use_approx=True,
                        )
                        cont = continuity(
                            X=original[:n_samples].float().to(self.device),
                            Z=aligned[:n_samples].float().to(self.device),
                            k=k,
                            use_approx=True,
                        )
                        result_dict[
                            f"{eval_dataset_name}/trustworthiness@{k}_{mod}_train"
                        ] = tw
                        result_dict[
                            f"{eval_dataset_name}continuity@{k}_{mod}_train"
                        ] = cont

            log_str = f"{eval_dataset_name.capitalize()} -"
            for m_name, m in metrics_dict.items():
                if "per_class" in m_name:
                    score = m.compute().detach().float().numpy().tolist()
                    logger.info(m_name)
                    for i, s in enumerate(score):
                        logger.info(f"  - Class {dataset_classes[i]}: {s:.4f}")
                    result_dict[f"{eval_dataset_name}/{m_name}/std"] = (
                        torch.std(m.compute().float()).detach().item()
                    )
                elif "confusion_matrix" in m_name:
                    # Stash the raw confusion matrix (numbers) for canonical CSV
                    # export by src/eval.py — independent of the <30-class plot.
                    self.eval_confusions[eval_dataset_name] = (
                        m.compute().detach().cpu().numpy()
                    )
                    if len(dataset_classes) < 30:
                        fig_, ax_ = m.plot(labels=dataset_classes)
                        result_dict[f"{eval_dataset_name}/{m_name}"] = wandb.Image(fig_)
                        plt.close(fig_)
                        plt.close("all")
                else:
                    score = m.compute().item()
                    log_str += f" {m_name}: {score:.3f},"
                    result_dict[f"{eval_dataset_name}/{m_name}"] = score
            logger.info(log_str[:-1])
            log_dict = {
                f"{alignment_layer_combination_str}/{k}": v
                for k, v in result_dict.items()
            } | {
                "counters/epoch": epoch,
                "counters/train_step": train_step,
            }
            if self.config["evaluation"]["plot_embedding_space"]:
                if type(l_aligned_image_feats) is not torch.Tensor:
                    l_aligned_image_feats = torch.cat(l_aligned_image_feats).cpu()
                fig_emb = embedding_plot_w_markers(
                    X=l_aligned_image_feats.numpy(),
                    y=np.concatenate(all_targets),
                    text_X=zero_shot_classifier.cpu().numpy(),
                    text_y=np.arange(len(dataset_classes)),
                    label_dict={i: x for i, x in enumerate(dataset_classes)},
                )
                log_dict[
                    f"{alignment_layer_combination_str}/{eval_dataset_name}/val_aligned_emb"
                ] = wandb.Image(fig_emb)
                plt.close(fig_emb)
                plt.close("all")

            if self.wandb_logging:
                wandb.log(log_dict)
            del log_dict

        if self.df_scores_zero_shot is None:
            self.df_scores_zero_shot = pd.DataFrame(columns=list(result_dict.keys()))
        self.df_scores_zero_shot.loc[len(self.df_scores_zero_shot)] = pd.Series(
            result_dict
        )
        # Canonical tidy-long CSV is written by src/eval.py from the returned
        # result_dict (results/<run_id>/eval/zero_shot.csv); no wide dump here.
        return result_dict

    def evaluate_retrieval(
        self,
        epoch: int,
        train_step: int,
        alignment_image: torch.nn.Module,
        alignment_text: torch.nn.Module,
        alignment_layer_combination: Tuple[int, int],
        alignment_layer_combination_str: str,
        additional_result_dict: Dict[str, str],
    ):
        result_dict = additional_result_dict.copy()
        image_layer_idx, text_layer_idx = alignment_layer_combination
        if self.eval_retrieval_datasets is None:
            return

        # move the layers and set evaluation mode
        alignment_image.eval()
        alignment_text.eval()

        alignment_image = alignment_image.to(self.device)
        alignment_text = alignment_text.to(self.device)

        token_level_retrieval = FeatureSpec.for_retrieval(
            self.config, "text"
        ).token_level

        for eval_dataset_name, e_dataset in self.eval_retrieval_datasets:
            eval_loader = DataLoader(
                e_dataset,
                batch_size=self.eval_batch_size,
                num_workers=self.config["evaluation"]["num_workers"],
                drop_last=False,
                shuffle=False,
                pin_memory=False,
            )
            eval_text_mask = None
            eval_x_mask = None
            if token_level_retrieval:
                (
                    image_features_val,
                    text_features_val,
                    eval_text_mask,
                    eval_x_mask,
                ) = self._load_eval_token_features(
                    eval_loader=eval_loader,
                    img_layer_idx=image_layer_idx,
                    txt_layer_idx=text_layer_idx,
                )
            else:
                img_spec = FeatureSpec.for_retrieval(self.config, "image")
                image_features_val = self.get_image_features(
                    loader=eval_loader,
                    lvm_model_name=self.lvm_model_name,
                    suffix=img_spec.cache_suffix("eval"),
                )
                text_features_val = self.get_text_features(
                    loader=eval_loader,
                    llm_model_name=self.llm_model_name,
                    suffix=f"eval-{self.config['features']['pool_txt']}",
                )
            num_samples = image_features_val.shape[0]

            # drop duplicates for fair comparison
            if (
                self.config["evaluation"]["drop_duplicates"]
                and hasattr(eval_loader.dataset, "df")
                and (
                    "audio_path" if self.x_modality == "audio" else "image_path"
                ) in eval_loader.dataset.df.columns
            ):
                unique_val_indices = eval_loader.dataset.df.drop_duplicates(
                    subset="audio_path" if self.x_modality == "audio" else "image_path"
                ).index
                image_features_val = image_features_val[unique_val_indices]
                text_features_val = text_features_val[unique_val_indices]

            aligned_image_feats = []
            aligned_text_feats = []
            for i in tqdm(
                range(0, num_samples, self.eval_batch_size),
                total=num_samples,
                desc=eval_dataset_name,
                file=sys.stdout,
            ):
                if token_level_retrieval:
                    # pool=none features are single-layer (N, T, D)
                    image_feats = image_features_val[i : i + self.eval_batch_size]
                    text_feats = text_features_val[i : i + self.eval_batch_size]
                else:
                    image_feats = image_features_val[
                        i : i + self.eval_batch_size, image_layer_idx
                    ]
                    text_feats = text_features_val[
                        i : i + self.eval_batch_size, text_layer_idx
                    ]
                image_feats = image_feats.float().to(self.device)
                text_feats = text_feats.float().to(self.device)

                if token_level_retrieval:
                    # Audio: ignore zero-padded tail tokens, exactly as training did.
                    # Image runs have eval_x_mask=None -> mask=None -> unchanged.
                    if eval_x_mask is not None:
                        image_feats = alignment_image(
                            image_feats,
                            mask=eval_x_mask[i : i + self.eval_batch_size].to(self.device),
                        )
                    else:
                        image_feats = alignment_image(image_feats)
                    if eval_text_mask is not None:
                        batch_mask = eval_text_mask[
                            i : i + self.eval_batch_size
                        ].to(self.device)
                        text_feats = alignment_text(text_feats, mask=batch_mask)
                    else:
                        text_feats = alignment_text(text_feats)
                else:
                    image_feats = alignment_image(image_feats)
                    text_feats = alignment_text(text_feats)

                aligned_image_feats.append(image_feats)
                aligned_text_feats.append(text_feats)

            aligned_image_feats = torch.cat(aligned_image_feats).cpu()
            aligned_text_feats = torch.cat(aligned_text_feats).cpu()

            df = e_dataset.df if hasattr(e_dataset, "df") else None
            # The "item" column the gallery is grouped/deduped by. Audio datasets
            # carry audio_path (ClothoDataset explodes 5 captions per clip into 5
            # rows sharing one path), image datasets carry image_path.
            item_col = "audio_path" if self.x_modality == "audio" else "image_path"
            recalls_i2t = retrieval_metrics_df(
                image_embeds=aligned_image_feats,
                text_embeds=aligned_text_feats,
                df=df,
                image_column=item_col,
                k_values=[1, 5, 10],
                batch_size=self.eval_batch_size,
            )
            # Text→image needs a UNIQUE-image gallery: the row-wise feats
            # duplicate each image once per caption, and ranking over those
            # identical duplicates collapses T2I R@1 onto R@5. Dedicated helper
            # dedups the gallery and gives each caption one relevant image.
            recalls_t2i = text_to_image_retrieval_metrics(
                text_embeds=aligned_text_feats,
                image_embeds=aligned_image_feats,
                df=df,
                image_column=item_col,
                k_values=[1, 5, 10],
                batch_size=self.eval_batch_size,
            )
            recalls_i2t = {f"I2T-{k}": v for k, v in recalls_i2t.items()}
            recalls_t2i = {f"T2I-{k}": v for k, v in recalls_t2i.items()}
            recalls = recalls_i2t | recalls_t2i

            log_str = f"{eval_dataset_name.capitalize()} -"
            for m_name, score in recalls.items():
                log_str += f" {m_name}: {score:.3f},"
                result_dict[f"{eval_dataset_name}/{m_name}"] = score
            logger.info(log_str[:-1])
            log_dict = {
                f"{alignment_layer_combination_str}/{k}": v
                for k, v in result_dict.items()
            } | {
                "counters/epoch": epoch,
                "counters/train_step": train_step,
            }

            if self.config["evaluation"]["plot_embedding_space"]:
                l_aligned_feats = torch.cat(
                    [aligned_image_feats, aligned_text_feats]
                ).cpu()
                l_aligned_targets = np.ones((len(l_aligned_feats),))
                l_aligned_targets[: len(aligned_image_feats)] = 0
                label_dict = {0: "images", 1: "texts"}

                fig_emb = embedding_plot(
                    X=l_aligned_feats.numpy(),
                    y=l_aligned_targets,
                    label_dict=label_dict,
                    return_figure=True,
                )
                log_dict[
                    f"{alignment_layer_combination_str}/{eval_dataset_name}/val_aligned_emb"
                ] = wandb.Image(fig_emb)
                log_dict[
                    f"{alignment_layer_combination_str}/{eval_dataset_name}/modality_gap"
                ] = (
                    aligned_image_feats.mean(dim=0) - aligned_text_feats.mean(dim=0)
                ).norm(
                    p=2
                )
                plt.close(fig_emb)
                plt.close("all")

            if self.wandb_logging:
                wandb.log(log_dict)
            del log_dict

        if self.df_scores_retrieval is None:
            self.df_scores_retrieval = pd.DataFrame(columns=list(result_dict.keys()))
        self.df_scores_retrieval.loc[len(self.df_scores_retrieval)] = pd.Series(
            result_dict
        )
        # Canonical tidy-long CSV is written by src/eval.py from the returned
        # result_dict (results/<run_id>/eval/retrieval.csv); no wide dump here.
        return result_dict
