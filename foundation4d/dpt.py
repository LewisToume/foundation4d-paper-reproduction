import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbone import DPTDecoder


class ResidualConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, feature):
        return feature + self.convs(feature)


class RefineBlock(nn.Module):
    def __init__(self, channels, has_skip):
        super().__init__()
        self.skip = ResidualConv(channels) if has_skip else None
        self.refine = ResidualConv(channels)
        self.project = nn.Conv2d(channels, channels, 1)

    def forward(self, feature, lateral, size):
        if self.skip is not None:
            feature = feature + self.skip(lateral)
        feature = self.refine(feature)
        return self.project(F.interpolate(feature, size, mode="bilinear", align_corners=False))


class ReferenceDPT(nn.Module):
    """Four VGGT-style reassembly scales and independent dense output layers."""

    def __init__(self, config, outputs):
        super().__init__()
        channels = config.dense_channels
        widths = (channels, 2 * channels, 4 * channels, 4 * channels)
        input_width = 2 * config.width
        self.norm = nn.LayerNorm(input_width)
        self.projections = nn.ModuleList(nn.Conv2d(input_width, width, 1) for width in widths)
        self.resize = nn.ModuleList(
            (
                nn.ConvTranspose2d(widths[0], widths[0], 4, stride=4),
                nn.ConvTranspose2d(widths[1], widths[1], 2, stride=2),
                nn.Identity(),
                nn.Conv2d(widths[3], widths[3], 3, stride=2, padding=1),
            )
        )
        self.lateral = nn.ModuleList(nn.Conv2d(width, channels, 3, padding=1, bias=False) for width in widths)
        self.refinements = nn.ModuleList(RefineBlock(channels, index < 3) for index in range(4))
        hidden = max(1, channels // 2)
        self.reduce = nn.Conv2d(channels, hidden, 3, padding=1)
        self.output = nn.Sequential(nn.Conv2d(hidden, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, outputs, 1))
        self.size = (config.output_size, config.output_size)
        self.checkpointing = config.checkpointing

    def decode(self, *maps):
        levels = [
            lateral(resize(project(self.norm(feature.movedim(1, -1)).movedim(-1, 1))))
            for feature, project, resize, lateral in zip(maps, self.projections, self.resize, self.lateral)
        ]
        value = levels[-1]
        for index in (3, 2, 1, 0):
            size = levels[index - 1].shape[-2:] if index else tuple(s * 2 for s in levels[0].shape[-2:])
            value = self.refinements[index](value, levels[index], size)
        value = F.interpolate(self.reduce(value), self.size, mode="bilinear", align_corners=False)
        return self.output(value)

    def forward(self, maps):
        # Keep full-resolution convolution activations bounded per view.
        outputs = []
        for views in zip(*(feature.split(1) for feature in maps)):
            if self.training and self.checkpointing:
                outputs.append(checkpoint(self.decode, *views, use_reentrant=False))
            else:
                outputs.append(self.decode(*views))
        return torch.cat(outputs)


def make_dpt(config, outputs):
    return ReferenceDPT(config, outputs) if config.reference_architecture else DPTDecoder(config, outputs)
