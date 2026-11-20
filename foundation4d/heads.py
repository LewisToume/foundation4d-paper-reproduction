from torch import nn
from torch.nn import functional as F

from .backbone import DPTDecoder
from .geometry import interpolate_poses, inverse, quaternion_matrix, transform


class PoseHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            config.width, config.aggregate_heads, 4 * config.width, dropout=0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.regressor = nn.Linear(config.width, 7)
        nn.init.normal_(self.regressor.weight, std=0.001)
        nn.init.zeros_(self.regressor.bias)

    def forward(self, tokens):
        values = self.regressor(self.transformer(tokens)).float()
        quaternion = values[..., 3:] + values.new_tensor([1, 0, 0, 0])
        return inverse(transform(quaternion_matrix(quaternion), values[..., :3] * 40))


class GeometryHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rig = PoseHead(config)
        self.ego = PoseHead(config)
        self.depth = DPTDecoder(config, 2)
        self.points = DPTDecoder(config, 4)
        self.semantic = DPTDecoder(config, config.semantics)

    def forward(self, shared, times, capture_times):
        b, t, v = capture_times.shape
        rig = self.rig(shared["rig"])
        ego = self.ego(shared["ego"])
        rig = inverse(rig[:, :1]) @ rig
        ego = inverse(ego[:, :1]) @ ego
        poses = interpolate_poses(ego, times, capture_times) @ rig[:, None]
        depth = self.depth(shared["maps"])
        points = self.points(shared["maps"])
        size = depth.shape[-1]
        depth = depth.reshape(b, t, v, 2, size, size)
        points = points.reshape(b, t, v, 4, size, size)
        return {
            "rig": rig,
            "ego": ego,
            "camera_poses": poses,
            "depth": F.softplus(depth[:, :, :, 0]) * 40,
            "depth_confidence": F.softplus(depth[:, :, :, 1]) + 1e-4,
            "aux_points": points[:, :, :, :3].movedim(3, -1) * 40,
            "point_confidence": F.softplus(points[:, :, :, 3]) + 1e-4,
            "semantics": self.semantic(shared["maps"]).reshape(b, t, v, -1, size, size),
        }


class FeaturePyramid(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.raw = nn.Conv2d(config.width, config.neck_channels, 1)
        self.context = nn.Conv2d(2 * config.width, config.neck_channels, 1)
        self.smooth = nn.ModuleList(
            nn.Conv2d(config.neck_channels, config.neck_channels, 3, padding=1) for _ in range(3)
        )

    def forward(self, raw, maps):
        value = self.raw(raw) + F.interpolate(
            self.context(maps[-1]), raw.shape[-2:], mode="bilinear", align_corners=False
        )
        levels = []
        for index, layer in enumerate(self.smooth):
            feature = F.adaptive_avg_pool2d(
                value, (max(1, value.shape[-2] // 2**index), max(1, value.shape[-1] // 2**index))
            )
            levels.append(layer(feature))
        return levels
