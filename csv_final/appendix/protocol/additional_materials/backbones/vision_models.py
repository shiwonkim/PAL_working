"""Vision encoder loader for feature extraction.

Mirror of ``text_models.load_llm`` for the image side: builds a timm vision
model + its preprocessing transform, set up to return per-block token features.
Moved out of ``FeatureStore.get_lvm`` so both encoder loaders live under
``encoders/`` (FeatureStore keeps a thin ``get_lvm`` wrapper). The only state it
needed from the store was ``img_size`` and ``device``, now explicit args.
"""

import torch
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torchvision.models.feature_extraction import create_feature_extractor

from src.datasets.data_utils import _ensure_rgb_image


# ---------------------------------------------------------------------------
# HF transformers Dinov2 branch (e.g. RAD-DINO, a DINOv2 ViT-B/14 pretrained on
# chest X-rays). These ship as transformers ``Dinov2Model`` checkpoints, not timm
# — torch.fx (create_feature_extractor) cannot trace them — so we read per-layer
# token features via ``output_hidden_states`` and expose them in the SAME contract
# the timm path returns: an ordered dict of block outputs ``(B, T, D)`` with the
# CLS token at index 0 (RAD-DINO has 1 prefix token, no registers — like DINOv2).
# Select via config ``lvm_model_name: "hf-dinov2:<repo>"`` or any name containing
# "rad-dino".
# ---------------------------------------------------------------------------
def _hf_dinov2_repo(lvm_model_name):
    if lvm_model_name.startswith("hf-dinov2:"):
        return lvm_model_name[len("hf-dinov2:"):]
    if "rad-dino" in lvm_model_name.lower():
        return lvm_model_name
    return None


class _HFProcTransform:
    """Picklable torchvision-style transform wrapping an HF image processor."""

    def __init__(self, proc):
        self.proc = proc

    def __call__(self, img):
        img = _ensure_rgb_image(img)
        return self.proc(images=img, return_tensors="pt")["pixel_values"][0]


class _HFDinov2FeatureExtractor(torch.nn.Module):
    """Mimics the timm feature-extractor contract for an HF Dinov2Model."""

    num_prefix_tokens = 1

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values, output_hidden_states=True)
        hs = out.hidden_states[1:]  # drop the pre-block embedding; keep 12 blocks
        return {f"blocks.{i}.add_1": hs[i] for i in range(len(hs))}


def _load_hf_dinov2(repo, img_size, device):
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(device).eval()
    native = int(getattr(model.config, "image_size", 518))
    if img_size is not None and int(img_size) != native:
        # DINOv2 is fixed-resolution here (native pretraining size); honouring a
        # different size would need interpolate_pos_encoding — keep native for quality.
        logger_msg = f"[load_lvm] ignoring img_size={img_size}; RAD-DINO runs at native {native}"
        print(logger_msg)
    transform = _HFProcTransform(proc)
    return _HFDinov2FeatureExtractor(model).to(device).eval(), transform


# Per-model extra kwargs for timm.create_model. Some DINOv2-family hf-hub
# checkpoints (e.g. pathology UNI) use LayerScale (blocks.*.ls{1,2}.gamma); timm
# only builds those params when ``init_values`` is passed, so without it the
# pretrained state_dict fails to load. NOTE: do NOT set ``dynamic_img_size`` here
# — it inserts control flow into pos-embed resampling that torch.fx (used by
# create_feature_extractor below) cannot trace.
_LVM_EXTRA_KWARGS = {
    "hf-hub:MahmoodLab/UNI": {"init_values": 1e-5},
}


def load_lvm(lvm_model_name, img_size=None, device="cpu"):
    """Build a vision encoder + transform that yields per-layer token features.

    Returns ``(vision_model, transform)``. ``vision_model`` is wrapped in a
    feature extractor returning every transformer block's output
    (``blocks.{i}.add_1``); only ViT-family models are supported.
    """
    hf_repo = _hf_dinov2_repo(lvm_model_name)
    if hf_repo is not None:
        return _load_hf_dinov2(hf_repo, img_size, device)

    model_kwargs = dict(_LVM_EXTRA_KWARGS.get(lvm_model_name, {}))
    if img_size is not None:
        model_kwargs["img_size"] = int(img_size)
    vision_model = timm.create_model(
        lvm_model_name, pretrained=True, **model_kwargs
    )
    data_config = resolve_data_config(
        vision_model.pretrained_cfg, model=vision_model
    )
    if img_size is not None:
        data_config["input_size"] = (3, int(img_size), int(img_size))
        data_config["crop_pct"] = 1.0
    transform = create_transform(**data_config)
    transform.transforms = [_ensure_rgb_image] + transform.transforms

    # ViT-family (timm DINOv2, hf-hub UNI, …): every transformer block exposes a
    # residual-add node ``blocks.{i}.add_1``. Broadened from a name substring
    # check to ``hasattr(blocks)`` so hf-hub ViTs whose name lacks "vit"
    # (e.g. "hf-hub:MahmoodLab/UNI") are covered too.
    if hasattr(vision_model, "blocks"):
        return_nodes = [
            f"blocks.{i}.add_1" for i in range(len(vision_model.blocks))
        ]
    else:
        raise NotImplementedError(f"unknown model {lvm_model_name}")
    vision_model = create_feature_extractor(vision_model, return_nodes=return_nodes)
    vision_model = vision_model.to(device)
    vision_model = vision_model.eval()
    return vision_model, transform
