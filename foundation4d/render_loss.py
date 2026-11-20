import torch
from torch import nn
from torch.nn import functional as F

from .gaussian import render
from .geometry import pointmap


class RenderingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import lpips

        self.perceptual = lpips.LPIPS(net="vgg").requires_grad_(False)

    def forward(self, output, batch):
        gaussian = output["gaussian"]
        losses = []
        for batch_index, frames in enumerate(batch["render_frames"]):
            for target in frames:
                n = gaussian["depth"].shape[-1]
                rgb = F.interpolate(target["images"], (n, n), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
                for camera in range(len(rgb)):
                    value = render(
                        gaussian["scenes"][batch_index],
                        target["cameras"][camera],
                        target["camera_poses"][camera],
                        n,
                        n,
                        gaussian["sky"][batch_index],
                        gaussian["affine_matrix"][batch_index, camera],
                        gaussian["affine_bias"][batch_index, camera],
                        target,
                    )
                    semantic = target["semantics"][camera]
                    valid = (semantic != 255) & (semantic != 20) & (semantic != 19)
                    foreground = semantic != 10
                    pixels = (
                        F.mse_loss(value["rgb"][valid], rgb[camera][valid]) if valid.any() else value["rgb"].sum() * 0
                    )
                    masked = torch.where(valid[..., None], value["rgb"], rgb[camera])
                    perceptual = self.perceptual(
                        masked.permute(2, 0, 1)[None] * 2 - 1, rgb[camera].permute(2, 0, 1)[None] * 2 - 1
                    ).mean()
                    depth = target["depth"][camera]
                    supported = (depth > 0) & valid & (value["rays"][..., 2] > 0)
                    # gsplat 1.5.3 ED uses camera-Z depth; convert both operands to inverse ray distance.
                    predicted_inverse = value["rays"][..., 2] / value["z_depth"].clamp_min(0.1)
                    expected_inverse = value["rays"][..., 2] / depth.clamp_min(0.1)
                    distance = (
                        F.mse_loss(predicted_inverse[supported], expected_inverse[supported])
                        if supported.any()
                        else pixels * 0
                    )
                    opacity = (
                        F.mse_loss(value["alpha"][valid], foreground[valid].float()) if valid.any() else pixels * 0
                    )
                    losses.append(pixels + 0.2 * perceptual + 0.1 * distance + 2 * opacity)
        rendering = torch.stack(losses).mean()
        source = F.l1_loss(gaussian["source_colors"], gaussian["source_rgb"])
        identity = torch.eye(3, device=source.device)
        affine = (gaussian["affine_matrix"] - identity).square().mean() + gaussian["affine_bias"].square().mean()
        # Normals derived from independently supervised camera-Z and the provided reference poses.
        points, valid = pointmap(batch["depth"], batch["cameras"], batch["camera_poses"])
        dx = points[..., 1:-1, 2:, :] - points[..., 1:-1, :-2, :]
        dy = points[..., 2:, 1:-1, :] - points[..., :-2, 1:-1, :]
        expected = F.normalize(torch.linalg.cross(dx, dy, dim=-1), dim=-1)
        positive = batch["depth"] > 0
        support = (
            positive[..., 1:-1, 1:-1]
            & positive[..., 1:-1, 2:]
            & positive[..., 1:-1, :-2]
            & positive[..., 2:, 1:-1]
            & positive[..., :-2, 1:-1]
        )
        actual = gaussian["source_normals"][..., 1:-1, 1:-1, :]
        normal = (1 - (actual * expected).sum(-1).abs())[support].mean() if support.any() else source * 0
        # Observed source sky rays supervise cubemap colors through differentiable sampling.
        from .gaussian import sample_sky
        from .geometry import camera_rays

        sky_losses = []
        for index in range(len(batch["images"])):
            for time in range(batch["images"].shape[1]):
                for view in range(batch["images"].shape[2]):
                    mask = batch["semantics"][index, time, view] == 10
                    if mask.any():
                        rays = camera_rays(batch["cameras"][index, time, view], *mask.shape)
                        world = torch.einsum("ij,hwj->hwi", batch["camera_poses"][index, time, view, :3, :3], rays)
                        color = sample_sky(gaussian["sky"][index], world)
                        sky_losses.append(F.l1_loss(color[mask], gaussian["source_rgb"][index, time, view][mask]))
        sky = torch.stack(sky_losses).mean() if sky_losses else gaussian["sky"].sum() * 0
        return rendering + 0.01 * source + 0.2 * normal + 0.01 * sky + 0.01 * affine
