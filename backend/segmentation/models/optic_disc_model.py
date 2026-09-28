"""
DeepLabV3+ Architecture for Optic Disc/Cup Segmentation
=========================================================
Dual-class semantic segmentation for optic disc and optic cup.
Used to compute Cup-to-Disc Ratio (CDR) — the primary glaucoma biomarker.

Architecture:
    Backbone: ResNet-50 (pretrained on ImageNet)
    Decoder: DeepLabV3+ with ASPP (Atrous Spatial Pyramid Pooling)
    Output: 3-channel (background, disc, cup)

Reference: Chen et al. "Encoder-Decoder with Atrous Separable Convolution
for Semantic Image Segmentation" (ECCV 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ASPPModule(nn.Module):
    """
    Atrous Spatial Pyramid Pooling.
    Captures multi-scale context using parallel dilated convolutions.
    Essential for optic disc segmentation where disc size varies
    significantly across patients and imaging conditions.
    """
    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()

        # 1×1 convolution
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 3×3 convolutions with increasing dilation rates
        # Rate 6: captures local disc features
        self.conv3x3_rate6 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6,
                      dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Rate 12: captures disc-level context
        self.conv3x3_rate12 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12,
                      dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Rate 18: captures global retinal context
        self.conv3x3_rate18 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18,
                      dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Global average pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Projection after concatenation
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]

        # Parallel branches
        out1 = self.conv1x1(x)
        out2 = self.conv3x3_rate6(x)
        out3 = self.conv3x3_rate12(x)
        out4 = self.conv3x3_rate18(x)
        out5 = self.global_pool(x)
        out5 = F.interpolate(out5, size=size, mode='bilinear',
                             align_corners=True)

        # Concatenate all branches
        combined = torch.cat([out1, out2, out3, out4, out5], dim=1)
        return self.project(combined)


class DeepLabV3PlusDecoder(nn.Module):
    """
    DeepLabV3+ decoder with low-level feature fusion.
    Combines high-level semantic features from ASPP with
    low-level spatial details from early encoder layers.
    """
    def __init__(self, low_level_channels: int = 256,
                 aspp_channels: int = 256,
                 num_classes: int = 3):
        super().__init__()

        # Reduce low-level features
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # Fuse high-level + low-level features
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(aspp_channels + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, high_level: torch.Tensor,
                low_level: torch.Tensor) -> torch.Tensor:
        # Reduce low-level channels
        low_level = self.low_level_conv(low_level)

        # Upsample high-level to match low-level spatial dims
        high_level = F.interpolate(
            high_level, size=low_level.shape[2:],
            mode='bilinear', align_corners=True
        )

        # Concatenate and fuse
        fused = torch.cat([high_level, low_level], dim=1)
        return self.fuse_conv(fused)


class OpticDiscDeepLab(nn.Module):
    """
    DeepLabV3+ model for optic disc and cup segmentation.

    Input: (B, 3, H, W) — RGB retinal image
    Output: (B, 3, H, W) — per-pixel class probabilities
        Channel 0: Background
        Channel 1: Optic Disc
        Channel 2: Optic Cup

    The Cup-to-Disc Ratio is computed from the segmented areas:
        CDR = area(cup) / area(disc)

    CDR > 0.6 is clinically suspicious for glaucoma.
    CDR > 0.7 is a strong indicator of glaucomatous damage.
    """
    def __init__(self, num_classes: int = 3, pretrained_backbone: bool = True):
        super().__init__()

        # ResNet-50 backbone
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
            if pretrained_backbone else None
        )

        # Encoder: extract features at two levels
        # Low-level: after layer1 (stride 4, 256 channels)
        self.initial = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1 = resnet.layer1   # 256 channels, stride 4
        self.layer2 = resnet.layer2   # 512 channels, stride 8
        self.layer3 = resnet.layer3   # 1024 channels, stride 16
        self.layer4 = resnet.layer4   # 2048 channels, stride 32

        # ASPP module on top of layer4
        self.aspp = ASPPModule(2048, 256)

        # Decoder
        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=256,
            aspp_channels=256,
            num_classes=num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder
        x = self.initial(x)
        low_level = self.layer1(x)   # Low-level features (stride 4)
        x = self.layer2(low_level)
        x = self.layer3(x)
        x = self.layer4(x)

        # ASPP
        high_level = self.aspp(x)

        # Decoder
        logits = self.decoder(high_level, low_level)

        # Upsample to input resolution
        logits = F.interpolate(
            logits, size=input_size,
            mode='bilinear', align_corners=True
        )

        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions (argmax) instead of logits."""
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
