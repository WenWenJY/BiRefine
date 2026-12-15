import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet_att_twostream_light_joint import Encoder, InteractiveDecoder


class CenterlineGuidedMaskRefinement(nn.Module):
    """Refine foreground logits with predicted centerline structure."""

    def __init__(self, hidden_channels: int = 16, mode: str = "full"):
        super().__init__()
        valid_modes = {"full", "logits", "support"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mask refinement mode: {mode}")
        self.mode = mode
        in_channels = 3 if mode == "full" else 2
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, mask_logits: torch.Tensor, centerline_logits: torch.Tensor) -> torch.Tensor:
        center_prob = torch.sigmoid(centerline_logits)
        center_support = F.max_pool2d(center_prob, kernel_size=7, stride=1, padding=3)
        if self.mode == "logits":
            features = torch.cat([mask_logits, centerline_logits], dim=1)
        elif self.mode == "support":
            features = torch.cat([mask_logits, center_support], dim=1)
        else:
            features = torch.cat([mask_logits, centerline_logits, center_support], dim=1)
        residual = self.refine(features)
        return mask_logits + residual


class FeatureInteractionAdapter(nn.Module):
    def __init__(self, channels: int, mode: str):
        super().__init__()
        valid_modes = {"residual_gate", "direct_gate", "additive", "concat"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported feature interaction mode: {mode}")
        self.mode = mode
        if mode in {"residual_gate", "direct_gate"}:
            self.transform = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.Sigmoid(),
            )
        elif mode == "concat":
            self.transform = nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU6(inplace=True),
            )
        else:
            self.transform = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, centerline_feat: torch.Tensor, map_feat: torch.Tensor) -> torch.Tensor:
        if centerline_feat.shape[2:] != map_feat.shape[2:]:
            map_feat = F.interpolate(map_feat, size=centerline_feat.shape[2:], mode="bilinear", align_corners=False)
        if self.mode == "concat":
            return self.transform(torch.cat([centerline_feat, map_feat], dim=1))
        guide = self.transform(map_feat)
        if self.mode == "residual_gate":
            return centerline_feat * (1.0 + guide)
        if self.mode == "direct_gate":
            return centerline_feat * guide
        return centerline_feat + guide


class ConfigurableInteractiveDecoder(InteractiveDecoder):
    def __init__(self, is_map_decoder: bool = False, interaction_mode: str = "residual_gate"):
        super().__init__(is_map_decoder=is_map_decoder)
        self.interaction_mode = interaction_mode
        if not self.is_map_decoder:
            if interaction_mode == "none":
                for name in ("gate_32", "gate_64", "gate_128", "gate_final"):
                    if hasattr(self, name):
                        delattr(self, name)
            elif interaction_mode != "residual_gate":
                self.gate_32 = FeatureInteractionAdapter(128, interaction_mode)
                self.gate_64 = FeatureInteractionAdapter(64, interaction_mode)
                self.gate_128 = FeatureInteractionAdapter(32, interaction_mode)
                self.gate_final = FeatureInteractionAdapter(16, interaction_mode)


class UnetAttentionTwoStreamBiRefine(nn.Module):
    """Bidirectional segmentation-centerline interaction model.

    Forward outputs match the existing two-stream segmentation models:
    `(seg, seg128, seg64, seg32, centerline, cl128, cl64, cl32)`.
    """

    def __init__(self, interaction_mode: str = "full"):
        super().__init__()
        valid_modes = {
            "full",
            "none",
            "s2c_only",
            "c2s_only",
            "residual_gate_no_cgmr",
            "direct_gate",
            "additive",
            "concat",
            "mask_refine_logits",
            "mask_refine_support",
        }
        if interaction_mode not in valid_modes:
            raise ValueError(f"Unsupported BiRefine interaction mode: {interaction_mode}")
        self.interaction_mode = interaction_mode
        self.encoder = Encoder()
        self.decoderMap = ConfigurableInteractiveDecoder(is_map_decoder=True)
        s2c_mode = {
            "full": "residual_gate",
            "none": "none",
            "s2c_only": "residual_gate",
            "c2s_only": "none",
            "residual_gate_no_cgmr": "residual_gate",
            "direct_gate": "direct_gate",
            "additive": "additive",
            "concat": "concat",
            "mask_refine_logits": "residual_gate",
            "mask_refine_support": "residual_gate",
        }[interaction_mode]
        self.decoderCenterline = ConfigurableInteractiveDecoder(is_map_decoder=False, interaction_mode=s2c_mode)
        if interaction_mode in {"none", "s2c_only", "residual_gate_no_cgmr"}:
            self.mask_refine = None
        else:
            refine_mode = "full"
            if interaction_mode == "mask_refine_logits":
                refine_mode = "logits"
            elif interaction_mode == "mask_refine_support":
                refine_mode = "support"
            self.mask_refine = CenterlineGuidedMaskRefinement(hidden_channels=16, mode=refine_mode)

    def forward(self, x):
        out1, out2, out3, out4, out5 = self.encoder(x.float())

        map_out, map_128, map_64, map_32, map_feat, map_f128, map_f64, map_f32 = self.decoderMap(
            out1, out2, out3, out4, out5
        )
        guide_features = None
        if self.interaction_mode not in {"none", "c2s_only"}:
            guide_features = (map_f32, map_f64, map_f128, map_feat)
        cl_out, cl_128, cl_64, cl_32 = self.decoderCenterline(
            out1, out2, out3, out4, out5, guide_features=guide_features
        )

        refined_map = map_out if self.mask_refine is None else self.mask_refine(map_out, cl_out)

        return (refined_map, map_128, map_64, map_32,
                cl_out, cl_128, cl_64, cl_32)


if __name__ == "__main__":
    net = UnetAttentionTwoStreamBiRefine()
    img = torch.zeros((1, 1, 256, 256))
    outputs = net(img)
    for idx, out in enumerate(outputs, start=1):
        print(f"out{idx}: {tuple(out.shape)}")
    total_params = sum(p.numel() for p in net.parameters())
    print(f"params_m: {total_params / 1e6:.3f}")

# out1: (1, 1, 256, 256)
# out2: (1, 1, 128, 128)
# out3: (1, 1, 64, 64)
# out4: (1, 1, 32, 32)
# out5: (1, 1, 256, 256)
# out6: (1, 1, 128, 128)
# out7: (1, 1, 64, 64)
# out8: (1, 1, 32, 32)
# params_m: 0.749