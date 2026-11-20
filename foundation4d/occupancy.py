import torch
from torch import nn
from torch.nn import functional as F

from .detection import ProjectiveAttention


class WindowAttention(nn.Module):
    def __init__(self, channels, heads, window):
        super().__init__()
        self.window = window
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x, height, width):
        b, _, c = x.shape
        size = self.window
        image = x.reshape(b, height, width, c)
        padded = F.pad(image, (0, 0, 0, (-width) % size, 0, (-height) % size))
        h, w = padded.shape[1:3]
        windows = (
            padded.reshape(b, h // size, size, w // size, size, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, size * size, c)
        )
        value = self.norm(windows)
        value = windows + self.attention(value, value, value, need_weights=False)[0]
        return (
            value.reshape(b, h // size, w // size, size, size, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, h, w, c)[:, :height, :width]
            .reshape(b, height * width, c)
        )


class OccupancyHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config.neck_channels
        self.position = nn.Sequential(nn.Linear(3, c), nn.ReLU(), nn.Linear(c, c))
        self.query = nn.Linear(3, c)
        self.self_layers = nn.ModuleList(
            WindowAttention(c, config.detection_heads, config.bev_window) for _ in range(config.occupancy_layers)
        )
        self.cross_layers = nn.ModuleList(ProjectiveAttention(config) for _ in self.self_layers)
        self.ffns = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
            for _ in self.self_layers
        )
        self.merge = nn.Linear(config.pillar_heights * c, c)
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(c, c, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(c, c, 4, 2, 1), nn.GELU()
        )
        z = config.occupancy_shape[2]
        self.binary = nn.Conv2d(c, z, 1)
        self.semantic = nn.Conv2d(c, z * config.occupancy_classes, 1)
        self.bev_semantic = nn.Conv2d(c, config.occupancy_classes, 1)
        h, w = config.bev_grid
        roi = config.occupancy_roi
        ys = roi[1] + (torch.arange(h) + 0.5) / h * (roi[4] - roi[1])
        xs = roi[0] + (torch.arange(w) + 0.5) / w * (roi[3] - roi[0])
        zs = roi[2] + (torch.arange(config.pillar_heights) + 0.5) / config.pillar_heights * (roi[5] - roi[2])
        y, x, z = torch.meshgrid(ys, xs, zs, indexing="ij")
        self.register_buffer("references", torch.stack((x, y, z), -1).reshape(-1, 3))
        self.register_buffer("roi", torch.tensor(roi))

    def forward(self, pyramid, cameras, extrinsics):
        b = cameras.shape[0]
        h, w = self.config.bev_grid
        p = self.config.pillar_heights
        refs = self.references[None].expand(b, -1, -1)
        normalized = (refs - self.roi[:3]) / (self.roi[3:] - self.roi[:3])
        position = self.position(normalized)
        x = self.query(normalized)
        for self_layer, cross, ffn in zip(self.self_layers, self.cross_layers, self.ffns):
            per_height = x.reshape(b, h * w, p, -1).permute(0, 2, 1, 3).flatten(0, 1)
            per_height = self_layer(per_height, h, w)
            x = per_height.reshape(b, p, h * w, -1).permute(0, 2, 1, 3).reshape_as(x)
            # Chunking bounds projective sampling activation memory without changing the operation.
            chunks = [
                cross(a, r, pyramid, cameras, extrinsics)
                for a, r in zip((x + position).split(2048, 1), refs.split(2048, 1))
            ]
            x = x + torch.cat(chunks, 1)
            x = x + ffn(x)
        bev = self.merge(x.reshape(b, h * w, p * self.config.neck_channels)).transpose(1, 2).reshape(b, -1, h, w)
        bev = self.upsample(bev)
        nx, ny, nz = self.config.occupancy_shape
        bev = F.interpolate(bev, (ny, nx), mode="bilinear", align_corners=False)
        binary = self.binary(bev).permute(0, 3, 2, 1)  # B,X,Y,Z
        semantic = self.semantic(bev).reshape(b, self.config.occupancy_classes, nz, ny, nx).permute(0, 4, 3, 2, 1)
        return {"binary": binary, "semantic": semantic, "bev": self.bev_semantic(bev).permute(0, 3, 2, 1)}
