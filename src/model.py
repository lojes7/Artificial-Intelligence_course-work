"""Four-scale U-Net and optional additive attention at each skip."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, width):
    # Keep resolution and avoid biases immediately before batch normalization.
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1, bias=False),
        nn.BatchNorm2d(width),
        nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1, bias=False),
        nn.BatchNorm2d(width),
        nn.ReLU(),
    )


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(width * 2, width // 2, 1),
            nn.ReLU(),
            nn.Conv2d(width // 2, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, skip, up):
        # One learnable weight per location, shared across skip channels.
        return skip * self.map(torch.cat((skip, up), 1))


class UNet(nn.Module):
    def __init__(self, width=32, attention=False, inputs=1):
        super().__init__()
        widths = [width * 2**i for i in range(5)]
        # Original checkpoints use one channel. R2 adds two co-registered planes.
        self.down = nn.ModuleList(block(a, b) for a, b in zip([inputs] + widths, widths))
        self.up = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.merge = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(
                nn.Sequential(nn.Conv2d(w * 2, w, 1), nn.Upsample(scale_factor=2, mode="nearest"))
            )
            if attention:
                self.gates.append(Gate(w))
            self.merge.append(block(w * 2, w))
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        # B x 1 x H x W logits. Sigmoid belongs in inference and Dice only.
        for i, layer in enumerate(self.up):
            x, skip = layer(x), skips[-2 - i]
            if self.gates:
                skip = self.gates[i](skip, x)
            x = self.merge[i](torch.cat([skip, x], 1))
        return self.out(x)


def loss(logits, target, dice_weight):
    # Batch Dice remains differentiable for empty slices within a minibatch.
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    if not dice_weight:
        return bce
    p = logits.sigmoid()
    dice = (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return (1 - dice_weight) * bce + dice_weight * (1 - dice)
