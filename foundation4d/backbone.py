import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def rotate_pairs(value):
    paired = value.unflatten(-1, (-1, 2))
    return torch.stack((-paired[..., 1], paired[..., 0]), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, qk_norm=False, rope_frequency=100.0):
        super().__init__()
        self.heads = heads
        self.rope_frequency = rope_frequency
        self.q_norm = nn.LayerNorm(width // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(width // heads) if qk_norm else nn.Identity()
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, tokens, positions=None):
        b, n, c = tokens.shape
        q, k, v = self.qkv(tokens).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        if positions is not None:
            # 2D rotary embeddings; special-token coordinates are zero.
            half = q.shape[-1] // 2
            frequency = self.rope_frequency ** (-torch.arange(0, half, 2, device=q.device).float() / half)
            angle = (positions.float()[..., None] * frequency).flatten(-2).repeat_interleave(2, -1)
            cosine, sine = angle.cos()[:, None].to(q.dtype), angle.sin()[:, None].to(q.dtype)
            q, k = q * cosine + rotate_pairs(q) * sine, k * cosine + rotate_pairs(k) * sine
        return self.output(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, width, heads, qk_norm=False, rope_frequency=100.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = Attention(width, heads, qk_norm, rope_frequency)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.scale1, self.scale2 = nn.Parameter(torch.ones(width) * 0.01), nn.Parameter(torch.ones(width) * 0.01)

    def forward(self, x, positions=None):
        x = x + self.scale1 * self.attention(self.norm1(x), positions)
        return x + self.scale2 * self.mlp(self.norm2(x))


class ImageEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        self.config = config
        if config.pretrained_encoder:
            self.dino = Dinov2Model.from_pretrained(config.encoder_name)
        elif config.encoder_architecture is not None:
            self.dino = Dinov2Model(Dinov2Config(**config.encoder_architecture))
        else:
            self.dino = Dinov2Model(
                Dinov2Config(
                    hidden_size=config.width,
                    num_hidden_layers=config.encoder_depth,
                    num_attention_heads=config.encoder_heads,
                    intermediate_size=4 * config.width,
                    image_size=config.image_size,
                    patch_size=config.patch,
                )
            )
        if self.dino.config.hidden_size != config.width:
            raise ValueError("Configured encoder width differs from the DINO checkpoint")
        config.encoder_architecture = self.dino.config.to_dict()
        if config.checkpointing:
            self.dino.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        tokens = self.dino(pixel_values=(images - self.mean) / self.std, return_dict=True).last_hidden_state[:, 1:]
        h, w = images.shape[-2] // self.config.patch, images.shape[-1] // self.config.patch
        return tokens.transpose(1, 2).reshape(len(images), self.config.width, h, w)


class Aggregator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.special = nn.Parameter(torch.randn(1, 1, 1, 6, config.width) * 0.02)
        args = (
            config.width,
            config.aggregate_heads,
            config.reference_architecture and config.aggregate_qk_norm,
            config.aggregate_rope_frequency,
        )
        self.local = nn.ModuleList(Block(*args) for _ in range(config.aggregate_layers))
        self.group = nn.ModuleList(Block(*args) for _ in range(config.aggregate_layers))

    def forward(self, features):
        b, t, v, c, h, w = features.shape
        size = self.config.aggregate_grid
        patches = features.flatten(0, 2)
        if (h, w) != (size, size):
            patches = F.interpolate(patches, (size, size), mode="bilinear", align_corners=False)
        patches = patches.flatten(2).transpose(1, 2).reshape(b, t, v, size * size, c)
        tokens = torch.cat((self.special.expand(b, t, v, -1, -1), patches), 3)
        n = tokens.shape[3]
        yy, xx = torch.meshgrid(
            torch.arange(size, device=features.device), torch.arange(size, device=features.device), indexing="ij"
        )
        position = torch.cat((torch.zeros(6, 2, device=features.device), torch.stack((yy, xx), -1).reshape(-1, 2)), 0)
        position = position[None].expand(b * t * v, -1, -1)

        def apply(block, value, coordinates):
            return (
                checkpoint(block, value, coordinates, use_reentrant=False)
                if self.training and self.config.checkpointing
                else block(value, coordinates)
            )

        snapshots = []
        readout_groups = {max(0, (i + 1) * len(self.local) // 4 - 1) for i in range(4)}
        for index, (local, group) in enumerate(zip(self.local, self.group)):
            within = apply(local, tokens.reshape(b * t * v, n, c), position).reshape(b, t, v, n, c)
            if index % 2 == 0:
                grouped = within.reshape(b * t, v * n, c)
                coords = position[: b * t].repeat(1, v, 1)
                tokens = apply(group, grouped, coords).reshape(b, t, v, n, c)
            else:
                grouped = within.transpose(1, 2).reshape(b * v, t * n, c)
                coords = position[: b * v].repeat(1, t, 1)
                tokens = apply(group, grouped, coords).reshape(b, v, t, n, c).transpose(1, 2)
            if index in readout_groups:
                snapshots.append(torch.cat((within, tokens), -1))
        # Four intermediate maps for independently parameterized DPT decoders.
        while len(snapshots) < 4:
            snapshots.insert(0, snapshots[0])
        maps = [
            x[:, :, :, 6:].flatten(0, 2).transpose(1, 2).reshape(b * t * v, 2 * c, size, size) for x in snapshots[-4:]
        ]
        pose_tokens = snapshots[-1] if self.config.reference_architecture else tokens
        return {
            "maps": maps,
            "rig": pose_tokens[:, 0, :, 0],
            "ego": pose_tokens[:, :, 0, 1],
            "context": tokens[:, :, :, 6:].mean(3),
        }


class DPTDecoder(nn.Module):
    def __init__(self, config, outputs):
        super().__init__()
        channels = config.dense_channels
        self.projections = nn.ModuleList(nn.Conv2d(2 * config.width, channels, 1) for _ in range(4))
        self.refinements = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.GELU(),
            )
            for _ in range(4)
        )
        self.output = nn.Conv2d(channels, outputs, 1)
        self.size = config.output_size

    def forward(self, maps):
        value = None
        base = maps[0].shape[-1]
        for index in (3, 2, 1, 0):
            size = max(1, base * 2 ** (1 - index))
            lateral = F.interpolate(
                self.projections[index](maps[index]), (int(size), int(size)), mode="bilinear", align_corners=False
            )
            value = (
                lateral
                if value is None
                else lateral + F.interpolate(value, lateral.shape[-2:], mode="bilinear", align_corners=False)
            )
            value = value + self.refinements[index](value)
        return F.interpolate(self.output(value), (self.size, self.size), mode="bilinear", align_corners=False)
