"""Pathology foundation models that turn a tile into a feature vector.

The default is Phikon-v2: it is not gated, so it downloads without a Hugging Face account, and
it was trained on many stains, not only H&E. The others need you to accept their terms on
Hugging Face and log in (`hf auth login`) first.

Each encoder returns one vector per tile: the class token of the last layer, unnormalised.
Downstream steps normalise if they need to.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_ENCODER = "phikon_v2"


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    hub_id: str
    dim: int
    library: str
    """'transformers' or 'timm': which library loads the weights."""
    gated: bool
    license: str


ENCODERS: dict[str, EncoderSpec] = {
    spec.name: spec
    for spec in [
        EncoderSpec("phikon_v2", "owkin/phikon-v2", 1024, "transformers", False, "Owkin non-commercial"),
        EncoderSpec("uni2_h", "MahmoodLab/UNI2-h", 1536, "timm", True, "CC-BY-NC-ND-4.0"),
        EncoderSpec("h_optimus_0", "bioptimus/H-optimus-0", 1536, "timm", True, "Apache-2.0"),
        EncoderSpec("h0_mini", "bioptimus/H0-mini", 768, "timm", True, "CC-BY-NC-ND-4.0"),
    ]
}


def get_spec(name: str) -> EncoderSpec:
    try:
        return ENCODERS[name]
    except KeyError:
        raise ValueError(f"Unknown encoder {name!r}, choose from {sorted(ENCODERS)}") from None


class Encoder:
    """A loaded model plus the preprocessing it expects.

    `transform` turns a PIL tile into a tensor; calling the encoder on a batch of those
    tensors returns an (N, dim) float32 tensor of features.
    """

    def __init__(self, spec: EncoderSpec, model: Any, transform: Callable, device: str):
        self.spec = spec
        self.model = model
        self.transform = transform
        self.device = device

    def __call__(self, batch: Any) -> Any:
        import torch

        batch = batch.to(self.device)
        with torch.inference_mode(), _autocast(self.device):
            if self.spec.library == "transformers":
                out = self.model(pixel_values=batch).last_hidden_state[:, 0]
            else:
                out = self.model(batch)
        return out.float()


def _autocast(device: str):
    import contextlib

    import torch

    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def pick_device(device: str | None = None) -> str:
    """The given device, else CUDA, else Apple MPS, else CPU."""
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(name: str = DEFAULT_ENCODER, device: str | None = None) -> Encoder:
    """Download (first time only) and load an encoder in eval mode."""
    spec = get_spec(name)
    device = pick_device(device)
    try:
        if spec.library == "transformers":
            model, transform = _load_transformers(spec)
        else:
            model, transform = _load_timm(spec)
    except ImportError as exc:
        raise ImportError("Encoders need the model extras: uv sync --extra models") from exc
    return Encoder(spec, model.eval().to(device), transform, device)


def _load_transformers(spec: EncoderSpec) -> tuple[Any, Callable]:
    from torchvision import transforms
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(spec.hub_id)
    size = processor.crop_size["height"] if hasattr(processor, "crop_size") else 224
    transform = transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(processor.image_mean, processor.image_std),
        ]
    )
    return AutoModel.from_pretrained(spec.hub_id), transform


def _load_timm(spec: EncoderSpec) -> tuple[Any, Callable]:
    import timm
    import torch
    from timm.data import create_transform, resolve_model_data_config

    kwargs: dict[str, Any] = {"num_classes": 0}
    if spec.name == "uni2_h":
        kwargs |= {
            "img_size": 224,
            "patch_size": 14,
            "depth": 24,
            "num_heads": 24,
            "init_values": 1e-5,
            "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2,
            "no_embed_class": True,
            "mlp_layer": timm.layers.SwiGLUPacked,
            "act_layer": torch.nn.SiLU,
            "reg_tokens": 8,
            "dynamic_img_size": True,
        }
    elif spec.name == "h_optimus_0":
        kwargs |= {"init_values": 1e-5, "dynamic_img_size": False}
    elif spec.name == "h0_mini":
        kwargs |= {"mlp_layer": timm.layers.SwiGLUPacked, "act_layer": torch.nn.SiLU}

    model = timm.create_model(f"hf-hub:{spec.hub_id}", pretrained=True, **kwargs)
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    return model, transform
