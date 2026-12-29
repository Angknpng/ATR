import torch
import torch.nn.functional as F
from torch import nn


def _make_scratch(in_channels, out_channels, groups=1):
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_channels[0], out_channels, kernel_size=3,
                                  stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_channels[1], out_channels, kernel_size=3,
                                  stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_channels[2], out_channels, kernel_size=3,
                                  stride=1, padding=1, bias=False, groups=groups)
    scratch.layer4_rn = nn.Conv2d(in_channels[3], out_channels, kernel_size=3,
                                  stride=1, padding=1, bias=False, groups=groups)
    return scratch


def _load_dinov3_backbone(repo_dir, checkpoint, encoder_size):
    hub_name = {
        "small": "dinov3_vits16",
        "base": "dinov3_vitb16",
        "large": "dinov3_vitl16",
    }.get(encoder_size, "dinov3_vitb16")
    if checkpoint is None:
        raise ValueError("dino_ckpt is required, matching SegDINO's --dino_ckpt.")
    return torch.hub.load(repo_dir, hub_name, source="local", weights=checkpoint)


class SegDINOHead(nn.Module):
    """SegDINO lightweight decoder and prediction head for four DINOv3 features."""

    def __init__(self, nclass, in_channels, features=128,
                 out_channels=(96, 192, 384, 768)):
        super(SegDINOHead, self).__init__()
        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0)
            for out_channel in out_channels
        ])
        self.scratch = _make_scratch(out_channels, features, groups=1)
        self.proj = nn.ConvTranspose2d(features, features, kernel_size=4,
                                       stride=4, padding=0, bias=False)
        self.output_conv = nn.Conv2d(features * 4, nclass, kernel_size=1, stride=1, padding=0)

    def _to_feature_map(self, feature, patch_h, patch_w):
        if feature.dim() == 4:
            return feature
        return feature.permute(0, 2, 1).reshape(feature.shape[0], feature.shape[-1], patch_h, patch_w)

    def forward(self, out_features, patch_h, patch_w):
        if len(out_features) != 4:
            raise AssertionError("Expected 4 fused features, got {}.".format(len(out_features)))

        out = []
        for project, feature in zip(self.projects, out_features):
            feature = self._to_feature_map(feature, patch_h, patch_w)
            out.append(project(feature))

        layer_1, layer_2, layer_3, layer_4 = out
        layer_1 = self.scratch.layer1_rn(layer_1)
        layer_2 = self.scratch.layer2_rn(layer_2)
        layer_3 = self.scratch.layer3_rn(layer_3)
        layer_4 = self.scratch.layer4_rn(layer_4)

        layer_1 = self.proj(layer_1)
        target_hw = layer_1.shape[-2:]
        layer_2 = F.interpolate(layer_2, size=target_hw, mode="bilinear", align_corners=True)
        layer_3 = F.interpolate(layer_3, size=target_hw, mode="bilinear", align_corners=True)
        layer_4 = F.interpolate(layer_4, size=target_hw, mode="bilinear", align_corners=True)

        fused = torch.cat([layer_1, layer_2, layer_3, layer_4], dim=1)
        return self.output_conv(fused)


class ResidualConvUnit(nn.Module):
    def __init__(self, channels, use_norm=False, use_depthwise=False, use_resscale=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels) if use_norm else nn.Identity()
        self.norm2 = nn.GroupNorm(32, channels) if use_norm else nn.Identity()
        self.conv1 = self._make_conv(channels, use_depthwise)
        self.conv2 = self._make_conv(channels, use_depthwise)
        self.act = nn.GELU()
        self.gamma = (
            nn.Parameter(torch.ones(1, channels, 1, 1))
            if use_resscale else None
        )

    @staticmethod
    def _make_conv(channels, use_depthwise):
        if use_depthwise:
            return nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                          padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, channels, kernel_size=1, stride=1,
                          padding=0, bias=True),
            )
        return nn.Conv2d(channels, channels, kernel_size=3, stride=1,
                         padding=1, bias=True)

    def forward(self, x):
        residual = x
        out = self.conv1(self.norm1(residual))
        out = self.act(out)
        out = self.conv2(self.norm2(out))
        if self.gamma is not None:
            out = self.gamma * out
        return out + residual


class FeatureFusionBlock(nn.Module):
    def __init__(
        self,
        channels,
        use_norm=False,
        use_depthwise=False,
        has_skip=True,
        use_resscale=False,
    ):
        super().__init__()
        self.skip_rcu = (
            ResidualConvUnit(channels, use_norm, use_depthwise, use_resscale)
            if has_skip else None
        )
        self.out_rcu = ResidualConvUnit(channels, use_norm, use_depthwise, use_resscale)
        self.out_conv = nn.Conv2d(channels, channels, kernel_size=1,
                                  stride=1, padding=0, bias=True)

    def forward(self, x, skip=None):
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(
                    skip,
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            assert skip.shape[-2:] == x.shape[-2:], (skip.shape, x.shape)
            x = x + self.skip_rcu(skip)
        x = self.out_rcu(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear",
                          align_corners=False)
        return self.out_conv(x)


class SegDINOv2Head(nn.Module):
    """DPT-style progressive decoder for four same-grid DINOv3 token features."""

    def __init__(self, nclass=1, in_channels=768, features=128,
                 use_norm=False, use_depthwise=False, deep_sup=False,
                 use_resscale=False):
        super().__init__()
        features = int(features)
        if features <= 0:
            raise ValueError("features must be positive, got {}.".format(features))
        if use_norm and features % 32 != 0:
            raise ValueError("features must be divisible by 32 when use_norm=True.")
        self.deep_sup = bool(deep_sup)
        self.use_resscale = bool(use_resscale)

        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, features, kernel_size=1, stride=1, padding=0)
            for _ in range(4)
        ])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(features, features, kernel_size=4,
                               stride=4, padding=0, bias=False),
            nn.ConvTranspose2d(features, features, kernel_size=2,
                               stride=2, padding=0, bias=False),
            nn.Identity(),
            nn.Conv2d(features, features, kernel_size=3, stride=2,
                      padding=1, bias=False),
        ])
        self.scratch = _make_scratch([features] * 4, features, groups=1)
        self.refinenet4 = FeatureFusionBlock(
            features, use_norm, use_depthwise, has_skip=False,
            use_resscale=self.use_resscale,
        )
        self.refinenet3 = FeatureFusionBlock(
            features, use_norm, use_depthwise, use_resscale=self.use_resscale
        )
        self.refinenet2 = FeatureFusionBlock(
            features, use_norm, use_depthwise, use_resscale=self.use_resscale
        )
        self.refinenet1 = FeatureFusionBlock(
            features, use_norm, use_depthwise, use_resscale=self.use_resscale
        )
        hidden = max(features // 2, 1)
        self.output_conv = nn.Sequential(
            nn.Conv2d(features, hidden, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, nclass, kernel_size=1, stride=1, padding=0),
        )
        if self.deep_sup:
            self.aux_heads = nn.ModuleList([
                nn.Conv2d(features, nclass, kernel_size=1, stride=1, padding=0)
                for _ in range(3)
            ])

    def _to_feature_map(self, feature, patch_h, patch_w):
        if feature.dim() == 4:
            return feature
        return feature.permute(0, 2, 1).reshape(
            feature.shape[0], feature.shape[-1], patch_h, patch_w
        )

    def forward(self, out_features, patch_h, patch_w):
        if len(out_features) != 4:
            raise AssertionError("Expected 4 fused features, got {}.".format(len(out_features)))

        layers = []
        for project, resize, feature in zip(self.projects, self.resize_layers, out_features):
            feature = self._to_feature_map(feature, patch_h, patch_w)
            layers.append(resize(project(feature)))

        layer_1, layer_2, layer_3, layer_4 = layers
        layer_1 = self.scratch.layer1_rn(layer_1)
        layer_2 = self.scratch.layer2_rn(layer_2)
        layer_3 = self.scratch.layer3_rn(layer_3)
        layer_4 = self.scratch.layer4_rn(layer_4)

        path_4 = self.refinenet4(layer_4)
        path_3 = self.refinenet3(path_4, layer_3)
        path_2 = self.refinenet2(path_3, layer_2)
        path_1 = self.refinenet1(path_2, layer_1)
        out = self.output_conv(path_1)
        if not self.deep_sup:
            return out
        side4 = self.aux_heads[0](path_4)
        side3 = self.aux_heads[1](path_3)
        side2 = self.aux_heads[2](path_2)
        return out, [side4, side3, side2]


class RGBTFusion(nn.Module):
    """RGB-T feature fusion hook; currently simple addition for each level."""

    def __init__(self, mode="add"):
        super(RGBTFusion, self).__init__()
        self.mode = mode

    def fuse_level(self, rgb_feature, thermal_feature, level):
        if self.mode == "add":
            return rgb_feature + thermal_feature
        raise NotImplementedError("Unsupported RGB-T fusion mode: {}".format(self.mode))

    def forward(self, rgb_features, thermal_features):
        if len(rgb_features) != len(thermal_features):
            raise AssertionError(
                "RGB/T feature count mismatch: {} vs {}.".format(
                    len(rgb_features), len(thermal_features)))
        return [
            self.fuse_level(rgb_feature, thermal_feature, level)
            for level, (rgb_feature, thermal_feature)
            in enumerate(zip(rgb_features, thermal_features))
        ]


