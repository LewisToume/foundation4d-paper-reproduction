import torch
from torch import nn
from torch.nn import functional as F

from .backbone import Block
from .dpt import make_dpt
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


class IterativePoseHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = 2 * config.width
        self.iterations = config.pose_iterations
        self.token_norm = nn.LayerNorm(width)
        self.adaptive_norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.trunk = nn.Sequential(*(Block(width, config.pose_heads) for _ in range(config.pose_layers)))
        self.trunk_norm = nn.LayerNorm(width)
        self.empty_pose = nn.Parameter(torch.zeros(1, 1, 7))
        self.pose_embedding = nn.Linear(7, width)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        self.regressor = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 7))
        nn.init.normal_(self.regressor[-1].weight, std=0.001)
        nn.init.zeros_(self.regressor[-1].bias)

    def forward(self, tokens):
        tokens = self.token_norm(tokens)
        normalized = self.adaptive_norm(tokens)
        estimate = None
        for _ in range(self.iterations):
            prior = self.empty_pose.expand(*tokens.shape[:2], -1) if estimate is None else estimate.detach()
            shift, scale, gate = self.modulation(self.pose_embedding(prior)).chunk(3, dim=-1)
            value = self.trunk(tokens + gate * (normalized * (1 + scale) + shift))
            delta = self.regressor(self.trunk_norm(value))
            estimate = delta if estimate is None else estimate + delta
        estimate = estimate.float()
        quaternion = F.normalize(estimate[..., 3:] + estimate.new_tensor([1, 0, 0, 0]), dim=-1)
        return inverse(transform(quaternion_matrix(quaternion), estimate[..., :3] * 40))


class GeometryHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        pose_head = IterativePoseHead if config.reference_architecture else PoseHead
        self.rig = pose_head(config)
        self.ego = pose_head(config)
        self.depth = make_dpt(config, 2)
        self.points = make_dpt(config, 4)
        self.semantic = make_dpt(config, config.semantics)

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
            nn.Conv2d(config.neck_channels, config.neck_channels, 3, padding=1) for _ in range(config.fpn_levels)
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


class TopDownFeaturePyramid(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.neck_channels
        count = config.fpn_levels
        self.raw = nn.ModuleList(nn.Conv2d(config.width, c, 1) for _ in range(count))
        self.context = nn.ModuleList(nn.Conv2d(2 * config.width, c, 1) for _ in range(count))
        self.smooth = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1) for _ in range(count))

    def forward(self, raw, maps):
        levels = []
        value = None
        for index in reversed(range(len(self.smooth))):
            size = tuple(max(1, n // (2**index)) for n in raw.shape[-2:])
            fine = self.raw[index](F.adaptive_avg_pool2d(raw, size))
            context = self.context[index](maps[-1 - index])
            lateral = fine + F.interpolate(context, size, mode="bilinear", align_corners=False)
            value = lateral if value is None else lateral + F.interpolate(value, size, mode="nearest")
            levels.append(self.smooth[index](value))
        return list(reversed(levels))
