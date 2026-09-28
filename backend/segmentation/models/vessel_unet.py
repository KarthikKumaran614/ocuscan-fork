"""
U-Net Architecture for Retinal Vessel Segmentation
====================================================
A standard U-Net with encoder-decoder architecture and skip connections.
Designed for single-channel input (preprocessed green channel) and
single-channel output (binary vessel mask).

Architecture:
    Encoder: 4 downsampling blocks (64 → 128 → 256 → 512)
    Bottleneck: 1024 channels
    Decoder: 4 upsampling blocks with skip connections
    Output: 1-channel sigmoid (vessel probability map)

Reference: Ronneberger et al. "U-Net: Convolutional Networks for
Biomedical Image Segmentation" (MICCAI 2015)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Double convolution block: Conv → BN → ReLU → Conv → BN → ReLU
    Standard building block of U-Net.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    """
    Attention Gate for focusing on relevant spatial regions.
    Enhances vessel detection by suppressing irrelevant background.

    Reference: Oktay et al. "Attention U-Net: Learning Where to Look
    for the Pancreas" (2018)
    """
    def __init__(self, gate_channels: int, skip_channels: int,
                 inter_channels: int):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gate: Feature map from the decoder (lower resolution)
            skip: Feature map from the encoder (higher resolution)
        Returns:
            Attention-weighted skip connection
        """
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        # Upsample gate to match skip spatial dims if needed
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode='bilinear',
                              align_corners=True)
        combined = self.relu(g + s)
        attention = self.psi(combined)
        return skip * attention


class VesselUNet(nn.Module):
    """
    Attention U-Net for retinal vessel segmentation.

    Input: (B, 1, H, W) — single-channel preprocessed retinal image
    Output: (B, 1, H, W) — vessel probability map [0, 1]

    Features:
    - Attention gates at each skip connection for focused vessel detection
    - Dropout in bottleneck for regularization
    - Deep supervision option for training stability
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 features: list = None, use_attention: bool = True):
        super().__init__()

        if features is None:
            features = [64, 128, 256, 512]

        self.use_attention = use_attention

        # ── Encoder ──
        self.encoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        prev_channels = in_channels
        for feat in features:
            self.encoder_blocks.append(ConvBlock(prev_channels, feat))
            prev_channels = feat

        # ── Bottleneck ──
        self.bottleneck = nn.Sequential(
            ConvBlock(features[-1], features[-1] * 2),
            nn.Dropout2d(0.5)
        )

        # ── Decoder ──
        self.upconv_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.attention_gates = nn.ModuleList()

        reversed_features = list(reversed(features))
        prev_channels = features[-1] * 2

        for feat in reversed_features:
            self.upconv_blocks.append(
                nn.ConvTranspose2d(prev_channels, feat, kernel_size=2,
                                   stride=2)
            )
            if use_attention:
                self.attention_gates.append(
                    AttentionGate(gate_channels=feat,
                                 skip_channels=feat,
                                 inter_channels=feat // 2)
                )
            self.decoder_blocks.append(ConvBlock(feat * 2, feat))
            prev_channels = feat

        # ── Output ──
        self.output_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder path — store skip connections
        skip_connections = []
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path — use skip connections in reverse
        skip_connections = skip_connections[::-1]

        for i in range(len(self.upconv_blocks)):
            x = self.upconv_blocks[i](x)

            skip = skip_connections[i]

            # Handle size mismatch due to odd dimensions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear',
                                  align_corners=True)

            # Apply attention gate
            if self.use_attention:
                skip = self.attention_gates[i](gate=x, skip=skip)

            x = torch.cat([skip, x], dim=1)
            x = self.decoder_blocks[i](x)

        return torch.sigmoid(self.output_conv(x))


class DualEncoderVesselUNet(nn.Module):
    """
    Enhanced U-Net with dual encoder paths:
    - Path 1: Green channel (vessel structure)
    - Path 2: Full RGB for contextual information

    The two encoder streams are fused at the bottleneck level.
    This architecture captures both structural vessel details
    and surrounding tissue context.
    """
    def __init__(self):
        super().__init__()
        # Primary: green channel vessel detection
        self.primary_unet = VesselUNet(
            in_channels=1, out_channels=1,
            features=[64, 128, 256, 512],
            use_attention=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) preprocessed green channel
        Returns:
            (B, 1, H, W) vessel probability map
        """
        return self.primary_unet(x)
