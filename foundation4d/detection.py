import torch
from torch import nn
from torch.nn import functional as F

from .geometry import project


def inverse_sigmoid(value):
    return torch.logit(value.clamp(1e-5, 1 - 1e-5))


class ProjectiveAttention(nn.Module):
    """Sample 3D offsets in all calibrated cameras and feature-pyramid levels."""

    def __init__(self, config):
        super().__init__()
        c = config.neck_channels
        self.points = config.sampling_points
        self.levels = config.fpn_levels
        self.offsets = nn.Linear(c, self.levels * self.points * 3)
        self.views = config.camera_count
        self.weights = nn.Linear(c, self.views * self.levels * self.points)
        self.output = nn.Linear(c, c)
        nn.init.zeros_(self.offsets.weight)
        nn.init.normal_(self.offsets.bias, std=0.5)

    def forward(self, queries, references, pyramid, cameras, extrinsics):
        b, q, c = queries.shape
        views = cameras.shape[1]
        offsets = self.offsets(queries).reshape(b, q, self.levels, self.points, 3)
        locations = references[:, :, None, None] + offsets
        weights = self.weights(queries).reshape(b, q, self.views, self.levels, self.points)[:, :, :views]
        sampled_levels, valid_levels = [], []
        for level, features in enumerate(pyramid):
            grid, valid = project(locations[:, :, level], cameras, extrinsics)
            sample = F.grid_sample(features.flatten(0, 1).float(), grid.flatten(0, 1).float(), align_corners=False)
            sampled_levels.append(sample.reshape(b, views, c, q, self.points).permute(0, 3, 1, 4, 2))
            valid_levels.append(valid.permute(0, 2, 1, 3))
        samples = torch.stack(sampled_levels, 3)  # B,Q,V,L,P,C
        valid = torch.stack(valid_levels, 3)
        weights = weights.float().masked_fill(~valid, -1e4).flatten(2).softmax(-1).reshape_as(weights) * valid
        return self.output((samples * weights[..., None]).sum((2, 3, 4)).to(queries.dtype))


class DetectionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.neck_channels
        self.reference_architecture = config.reference_architecture
        dropout = config.detection_dropout if self.reference_architecture else 0
        hidden = c * (config.detection_ffn_ratio if self.reference_architecture else 4)
        self.self_attention = nn.MultiheadAttention(c, config.detection_heads, dropout=dropout, batch_first=True)
        self.cross = ProjectiveAttention(config)
        self.norms = nn.ModuleList(nn.LayerNorm(c) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.Linear(hidden, c))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, position, references, pyramid, cameras, extrinsics, mask=None):
        if self.reference_architecture:
            q = x + position
            attended = self.self_attention(q, q, x, attn_mask=mask, need_weights=False)[0]
            x = self.norms[0](x + self.dropout(attended))
            x = self.norms[1](x + self.cross(x + position, references, pyramid, cameras, extrinsics))
            return self.norms[2](x + self.dropout(self.ffn(x)))
        q = self.norms[0](x) + position
        x = x + self.self_attention(q, q, self.norms[0](x), attn_mask=mask, need_weights=False)[0]
        x = x + self.cross(self.norms[1](x) + position, references, pyramid, cameras, extrinsics)
        return x + self.ffn(self.norms[2](x))


class DetectionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config.neck_channels
        self.reference_logits = nn.Parameter(torch.randn(config.queries, 3))
        self.position = nn.Sequential(nn.Linear(3, c), nn.ReLU(), nn.Linear(c, c))
        self.layers = nn.ModuleList(DetectionLayer(config) for _ in range(config.detection_layers))
        self.classifiers = nn.ModuleList(nn.Linear(c, config.detection_classes) for _ in self.layers)
        self.regressors = nn.ModuleList(
            nn.Sequential(nn.Linear(c, c), nn.ReLU(), nn.Linear(c, 10)) for _ in self.layers
        )
        self.aux2d = nn.Conv2d(c, config.detection_classes + 7, 1)
        for classifier in self.classifiers:
            nn.init.constant_(classifier.bias, -4.595)
        self.register_buffer("roi", torch.tensor(config.detection_roi, dtype=torch.float32))

    def denoising(self, targets, batch, device):
        groups = self.config.denoising_groups
        maximum = max((len(t["boxes"]) for t in targets), default=0)
        if maximum == 0 or groups == 0:
            return None, None, []
        count = 2 * maximum * groups
        refs = torch.rand(batch, count, 3, device=device)
        assignments = []
        for frame, target in enumerate(targets):
            boxes = target["boxes"].to(device)
            for group in range(groups):
                for negative in (0, 1):
                    start = (2 * group + negative) * maximum
                    noise = (torch.rand_like(boxes[:, :3]) * 2 - 1) * boxes[:, 3:6] * (0.5 + negative)
                    refs[frame, start : start + len(boxes)] = (boxes[:, :3] + noise - self.roi[:3]) / (
                        self.roi[3:] - self.roi[:3]
                    )
                    for index in range(len(boxes)):
                        assignments.append((frame, start + index, index, bool(negative)))
        mask = torch.zeros(self.config.queries + count, self.config.queries + count, dtype=torch.bool, device=device)
        mask[: self.config.queries, self.config.queries :] = True
        for group in range(groups):
            start = self.config.queries + 2 * group * maximum
            stop = start + 2 * maximum
            mask[start:stop, self.config.queries :] = True
            mask[start:stop, start:stop] = False
        return refs.clamp(1e-4, 1 - 1e-4), mask, assignments

    def forward(self, pyramid, cameras, extrinsics, targets=None):
        b, v = cameras.shape[:2]
        refs = self.reference_logits.sigmoid()[None].expand(b, -1, -1)
        mask, assignments = None, []
        dn_count = 0
        if self.training and targets is not None:
            dn, mask, assignments = self.denoising(targets, b, cameras.device)
            if dn is not None:
                dn_count = dn.shape[1]
                refs = torch.cat((refs, dn), 1)
        x = refs.new_zeros(b, refs.shape[1], self.config.neck_channels)
        layers = []
        for layer, classifier, regressor in zip(self.layers, self.classifiers, self.regressors):
            metric = refs * (self.roi[3:] - self.roi[:3]) + self.roi[:3]
            x = layer(x, self.position(refs), metric, pyramid, cameras, extrinsics, mask)
            parameters = regressor(x).float()
            center = (parameters[..., :3] + inverse_sigmoid(refs)).sigmoid()
            boxes = torch.cat((center * (self.roi[3:] - self.roi[:3]) + self.roi[:3], parameters[..., 3:]), -1)
            layers.append({"classes": classifier(x), "boxes": boxes})
            refs = center.detach()
        return {
            "layers": layers,
            "dn_count": dn_count,
            "dn_assignments": assignments,
            "aux2d": self.aux2d(pyramid[0].flatten(0, 1)).unflatten(0, (b, v)) if self.training else None,
        }


@torch.no_grad()
def decode_detection(output, queries, threshold=0.1, topk=300):
    layer = output["layers"][-1]
    results = []
    for logits, encoded in zip(layer["classes"][:, :queries], layer["boxes"][:, :queries]):
        scores, indices = logits.sigmoid().flatten().topk(min(topk, logits.numel()))
        keep = scores >= threshold
        scores, indices = scores[keep], indices[keep]
        labels = indices % logits.shape[-1]
        boxes = encoded[indices // logits.shape[-1]]
        yaw = torch.atan2(boxes[:, 6], boxes[:, 7])
        results.append(
            {
                "boxes": torch.cat((boxes[:, :3], boxes[:, 3:6].clamp(-4, 6).exp(), yaw[:, None]), -1),
                "velocity": boxes[:, 8:10],
                "labels": labels,
                "scores": scores,
            }
        )
    return results
