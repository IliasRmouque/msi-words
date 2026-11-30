"""Foundation models and their native input.

Each model sees a tile of its own input size at 0.5 um/px (20x), so the field of view
differs: 112 um for Virchow2 and UNI2-h, 224 um for CONCH.
"""

from dataclasses import dataclass
from typing import Callable

@dataclass
class Encoder:
    encode: Callable    # image batch -> embedding batch
    preprocess: Callable  # PIL image -> tensor
    dim: int
    input_px: int       # side of the tile the model takes


def _virchow2() -> Encoder:
    import timm
    import torch
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform
    from timm.layers import SwiGLUPacked

    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    model = model.cuda().eval()

    def encode(batch):
        tokens = model(batch)                  # class, 4 registers, 256 patches
        assert tokens.shape[1:] == (261, 1280), tokens.shape
        return torch.cat([tokens[:, 0], tokens[:, 5:].mean(1)], dim=1)

    preprocess = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return Encoder(encode, preprocess, 2560, 224)


def _uni2_h() -> Encoder:
    import timm
    import torch
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    model = timm.create_model(
        "hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
        num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
        no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
        reg_tokens=8, dynamic_img_size=True)
    model = model.cuda().eval()
    preprocess = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    return Encoder(model, preprocess, 1536, 224)


def _conch() -> Encoder:
    from conch.open_clip_custom import create_model_from_pretrained

    model, preprocess = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/CONCH")
    model = model.cuda().eval()

    def encode(batch):
        return model.encode_image(batch, proj_contrast=False, normalize=False)

    return Encoder(encode, preprocess, 512, 448)


PLIP_HUB = "vinid/plip"


def _plip() -> Encoder:
    """PLIP (CLIP ViT-B/32 fine-tuned on OpenPath). Stored: the projected image embedding
    (get_image_features, not normalised), i.e. already in PLIP's image-text space."""
    from torchvision import transforms
    from transformers import CLIPModel, CLIPImageProcessor

    model = CLIPModel.from_pretrained(PLIP_HUB).cuda().eval()
    proc = CLIPImageProcessor.from_pretrained(PLIP_HUB)
    size = proc.crop_size["height"]
    preprocess = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size), transforms.ToTensor(),
        transforms.Normalize(proc.image_mean, proc.image_std)])
    return Encoder(lambda batch: model.get_image_features(pixel_values=batch), preprocess, 512, size)


_BUILDERS = {"conch": _conch, "virchow2": _virchow2, "uni2_h": _uni2_h, "plip": _plip}


def build_encoder(name: str) -> Encoder:
    return _BUILDERS[name]()
