from .unet_att import UnetAttention
from .unet_att_light import LightweightUnetAttention
from .unet_att_twostream import UnetAttentionTwoStream
from .unet_att_twostream_light import UnetAttentionTwoStreamLightweight
from .unet_att_twostream_light_joint import UnetAttentionTwoStreamInteractive
from .unet_att_twostreamseg_birefine import UnetAttentionTwoStreamBiRefine

__all__ = [
    "UnetAttention",
    "LightweightUnetAttention",
    "UnetAttentionTwoStream",
    "UnetAttentionTwoStreamLightweight",
    "UnetAttentionTwoStreamInteractive",
    "UnetAttentionTwoStreamBiRefine"
]

def build_model(cfg):
    name = cfg.modelName
    if name == "unet_att":
        return UnetAttention().to(cfg.device)
    elif name in ["unet_att_light", "unet_att_light_seg"]:
        return LightweightUnetAttention().to(cfg.device)
    elif name in ["unet_att_twostream", "unet_att_twostreamseg"]:
        return UnetAttentionTwoStream().to(cfg.device)
    elif name in ["unet_att_twostream_light", "unet_att_twostreamseg_light"]:
        return UnetAttentionTwoStreamLightweight().to(cfg.device)
    elif name in ["unet_att_twostream_light_joint", "unet_att_twostreamseg_light_joint"]:
        return UnetAttentionTwoStreamInteractive().to(cfg.device)
    elif name == "unet_att_twostreamseg_birefine":
        return UnetAttentionTwoStreamBiRefine(interaction_mode=getattr(cfg, "interaction_mode", "full")).to(cfg.device)
    else:
        raise NotImplementedError(f"不支持模型 {name}")


