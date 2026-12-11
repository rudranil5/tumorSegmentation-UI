
import torch
import torch.nn as nn


# ============================================================
# 1. PDC BRANCH
# ============================================================

class PDCBranch(nn.Module):

    def __init__(self, in_channels, out_channels, dimensions, dilations):

        super().__init__()

        if dimensions == 2:
            Conv = nn.Conv2d
            BN = nn.BatchNorm2d
        elif dimensions == 3:
            Conv = nn.Conv3d
            BN = nn.BatchNorm3d
        else:
            raise ValueError("Dimensions must be 2 or 3")

        layers = []

        current_channels = in_channels

        for dilation in dilations:

            if dimensions == 2:
                dilation_value = (dilation, dilation)
            else:
                dilation_value = (dilation, dilation, dilation)

            layers.extend([
                Conv(
                    current_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=dilation_value,
                    dilation=dilation_value,
                    bias=False
                ),
                BN(out_channels),
                nn.ReLU(inplace=True)
            ])

            current_channels = out_channels

        self.branch = nn.Sequential(*layers)

    def forward(self, x):
        return self.branch(x)


# ============================================================
# 2. DIMENSION-AWARE PDC
# ============================================================

class AdaptivePDC(nn.Module):

    def __init__(self, in_channels, out_channels, dimensions):

        super().__init__()

        if dimensions not in (2, 3):
            raise ValueError("Use dimensions=2 or dimensions=3")

        self.dimensions = dimensions

        self.branch1 = PDCBranch(
            in_channels, out_channels, dimensions, [1]
        )

        self.branch2 = PDCBranch(
            in_channels, out_channels, dimensions, [1, 2]
        )

        self.branch3 = PDCBranch(
            in_channels, out_channels, dimensions, [1, 2, 3]
        )

        if dimensions == 2:
            self.fusion = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.fusion = nn.Sequential(
                nn.Conv3d(out_channels, out_channels, 1, bias=False),
                nn.BatchNorm3d(out_channels),
                nn.ReLU(inplace=True)
            )

    def forward(self, x, return_features=False):

        expected_ndim = self.dimensions + 2

        if x.ndim != expected_ndim:
            raise ValueError(
                f"PDC{self.dimensions}D expects "
                f"{expected_ndim}D input including batch and channels, "
                f"but received shape {tuple(x.shape)}"
            )

        # Parallel branches
        pdc1 = self.branch1(x)
        pdc2 = self.branch2(x)
        pdc3 = self.branch3(x)

        # Element-wise feature fusion
        combined = pdc1 + pdc2 + pdc3

        fused = self.fusion(combined)

        if return_features:
            return fused, {
                "branch1": pdc1,
                "branch2": pdc2,
                "branch3": pdc3,
                "combined": combined,
                "fused": fused
            }

        return fused


# ============================================================
# 3. AUTOMATIC 2D / 3D SELECTION
# ============================================================

class DimensionAwarePDC(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.pdc2d = AdaptivePDC(
            in_channels,
            out_channels,
            dimensions=2
        )

        self.pdc3d = AdaptivePDC(
            in_channels,
            out_channels,
            dimensions=3
        )

    def forward(self, x, return_features=False):

        if x.ndim == 4:
            # [B, C, H, W]
            return self.pdc2d(
                x,
                return_features=return_features
            )

        elif x.ndim == 5:
            # [B, C, D, H, W]
            return self.pdc3d(
                x,
                return_features=return_features
            )

        else:
            raise ValueError(
                "Expected 2D [B,C,H,W] or "
                "3D [B,C,D,H,W] input. "
                f"Received {tuple(x.shape)}"
            )
