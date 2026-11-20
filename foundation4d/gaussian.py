import copy

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import DPTDecoder
from .geometry import camera_rays, inverse, matrix_quaternion, pointmap, quaternion_matrix


def box_transform(boxes):
    yaw = boxes[:, 6]
    c, s = yaw.cos(), yaw.sin()
    rotation = torch.zeros(len(boxes), 3, 3, device=boxes.device)
    rotation[:, 0, 0] = c
    rotation[:, 0, 1] = -s
    rotation[:, 1, 0] = s
    rotation[:, 1, 1] = c
    rotation[:, 2, 2] = 1
    pose = torch.eye(4, device=boxes.device).repeat(len(boxes), 1, 1)
    pose[:, :3, :3] = rotation
    pose[:, :3, 3] = boxes[:, :3]
    return pose


class GaussianHead(nn.Module):
    def __init__(self, config, geometry_depth):
        super().__init__()
        self.config = config
        self.depth = copy.deepcopy(geometry_depth)
        self.attributes = DPTDecoder(config, 14)  # RGB residual3, scale3, quaternion4, opacity1, normal3
        self.sky_seed = nn.Linear(config.width, 6 * 32 * 4 * 4)
        self.sky_decoder = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 3, 1))
        self.affine = nn.Linear(config.width, 12)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, shared, images, cameras, poses, semantic_logits, actor_frames=None):
        b, t, v = images.shape[:3]
        n = self.config.output_size
        stride = self.config.gs_stride
        depth = F.softplus(self.depth(shared["maps"])[:, 0]) * 40
        depth = depth.reshape(b, t, v, n, n)
        attributes = self.attributes(shared["maps"]).reshape(b, t, v, 14, n, n).movedim(3, -1)
        points, valid = pointmap(depth, cameras, poses)
        rgb = (
            F.interpolate(images.flatten(0, 2), (n, n), mode="bilinear", align_corners=False)
            .reshape(b, t, v, 3, n, n)
            .movedim(3, -1)
        )
        color = (rgb + 0.1 * attributes[..., :3].tanh()).clamp(0, 1)
        scale = F.softplus(attributes[..., 3:6]) * 0.03 + 0.001
        quaternion = F.normalize(attributes[..., 6:10] + attributes.new_tensor([1, 0, 0, 0]), dim=-1)
        rotation = poses[..., :3, :3][..., None, None, :, :]
        quaternion = matrix_quaternion(rotation @ quaternion_matrix(quaternion))
        probabilities = semantic_logits.detach().float().softmax(3)
        allowed = 1 - probabilities[:, :, :, 10] - probabilities[:, :, :, 19] - probabilities[:, :, :, 20]
        if not self.training:
            label = semantic_logits.argmax(3)
            allowed = ((label != 10) & (label != 19) & (label != 20)).float()
        opacity = attributes[..., 10].sigmoid() * allowed * valid
        normal = F.normalize(attributes[..., 11:14], dim=-1)
        normal = torch.einsum("btvij,btvhwj->btvhwi", poses[..., :3, :3], normal)
        fields = {
            "means": points,
            "quaternions": quaternion,
            "scales": scale,
            "colors": color,
            "opacities": opacity,
            "normals": normal,
        }
        scenes = []
        for batch in range(b):
            scene = {
                key: value[batch, :, :, ::stride, ::stride].reshape(-1, *value.shape[5:])
                if value.ndim == 6
                else value[batch, :, :, ::stride, ::stride].reshape(-1)
                for key, value in fields.items()
            }
            actor_ids = torch.full((len(scene["means"]),), -1, dtype=torch.long, device=images.device)
            local_means = scene["means"].clone()
            local_rotations = quaternion_matrix(scene["quaternions"])
            per_frame = v * ((n + stride - 1) // stride) ** 2
            if actor_frames is not None:
                for time, actors in enumerate(actor_frames[batch]):
                    means = scene["means"][time * per_frame : (time + 1) * per_frame]
                    for box, identifier in zip(
                        actors["boxes_world"].to(images.device), actors["track_ids"].to(images.device)
                    ):
                        pose = box_transform(box[None])[0]
                        local = (means - pose[:3, 3]) @ pose[:3, :3]
                        inside = (local.abs() <= box[3:6] / 2).all(-1)
                        indices = inside.nonzero().flatten() + time * per_frame
                        actor_ids[indices] = identifier
                        local_means[indices] = local[inside]
                        local_rotations[indices] = pose[:3, :3].T @ local_rotations[indices]
            scene.update(actor_ids=actor_ids, local_means=local_means, local_rotations=local_rotations)
            scenes.append(scene)
        context = shared["context"].mean((1, 2))
        seed = self.sky_seed(context).reshape(b * 6, 32, 4, 4)
        sky = (
            self.sky_decoder(
                F.interpolate(
                    seed, (self.config.sky_resolution, self.config.sky_resolution), mode="bilinear", align_corners=False
                )
            )
            .sigmoid()
            .reshape(b, 6, 3, self.config.sky_resolution, self.config.sky_resolution)
        )
        affine = self.affine(shared["context"].mean(1)).float()
        matrix = affine[..., :9].reshape(b, v, 3, 3) + torch.eye(3, device=images.device)
        return {
            "scenes": scenes,
            "sky": sky,
            "affine_matrix": matrix,
            "affine_bias": affine[..., 9:],
            "source_colors": color,
            "source_rgb": rgb,
            "source_normals": normal,
            "depth": depth,
        }


def move_actors(scene, actors):
    means = scene["means"].clone()
    rotations = quaternion_matrix(scene["quaternions"])
    opacity = scene["opacities"].clone()
    known = torch.zeros_like(opacity, dtype=torch.bool)
    for box, identifier in zip(actors["boxes_world"].to(means.device), actors["track_ids"].to(means.device)):
        keep = scene["actor_ids"] == identifier
        pose = box_transform(box[None])[0]
        means[keep] = scene["local_means"][keep] @ pose[:3, :3].T + pose[:3, 3]
        rotations[keep] = pose[:3, :3] @ scene["local_rotations"][keep]
        known |= keep
    opacity[(scene["actor_ids"] >= 0) & ~known] = 0
    return means, matrix_quaternion(rotations), opacity


def sample_sky(cubemap, rays_world):
    x, y, z = rays_world.unbind(-1)
    absolute = rays_world.abs()
    axis = absolute.argmax(-1)
    positive = rays_world.gather(-1, axis[..., None])[..., 0] >= 0
    face = axis * 2 + (~positive).long()
    output = torch.zeros(*rays_world.shape[:-1], 3, device=cubemap.device)
    denominators = absolute.max(-1).values.clamp_min(1e-6)
    uv = torch.stack((torch.where(axis == 0, -z, x), torch.where(axis == 1, z, -y)), -1) / denominators[..., None]
    for index in range(6):
        sampled = F.grid_sample(cubemap[index : index + 1], uv[None], align_corners=False)[0].permute(1, 2, 0)
        output = torch.where((face == index)[..., None], sampled, output)
    return output


def render(scene, camera, pose, height, width, sky, affine, bias, actors=None):
    """gsplat 1.5.3 F-theta UT/Eval3D renderer with calibrated native polynomials."""
    from gsplat import rasterization
    from gsplat.cuda._wrapper import FThetaCameraDistortionParameters, FThetaPolynomialType

    if actors is None:
        means, quats, opacity = scene["means"], scene["quaternions"], scene["opacities"]
    else:
        means, quats, opacity = move_actors(scene, actors)
    parameters = FThetaCameraDistortionParameters()
    parameters.reference_poly = FThetaPolynomialType.ANGLE_TO_PIXELDIST
    parameters.angle_to_pixeldist_poly = camera[2:8].detach().cpu().tolist()
    parameters.pixeldist_to_angle_poly = camera[8:14].detach().cpu().tolist()
    parameters.max_angle = float(camera[19].detach().cpu())
    parameters.linear_cde = camera[16:19].detach().cpu().tolist()
    sx, sy = width / camera[14], height / camera[15]
    intrinsic = torch.eye(3, device=means.device)
    intrinsic[0, 0], intrinsic[1, 1] = sx, sy
    intrinsic[0, 2], intrinsic[1, 2] = sx * (camera[0] + 0.5) - 0.5, sy * (camera[1] + 0.5) - 0.5
    rendered, alpha, _ = rasterization(
        means.float(),
        quats.float(),
        scene["scales"].float(),
        opacity.float(),
        scene["colors"].float(),
        inverse(pose)[None].float(),
        intrinsic[None],
        width,
        height,
        camera_model="ftheta",
        with_ut=True,
        with_eval3d=True,
        ftheta_coeffs=parameters,
        packed=False,
        render_mode="RGB+ED",
    )
    rays = camera_rays(camera, height, width)
    world = torch.einsum("ij,hwj->hwi", pose[:3, :3], rays)
    color = rendered[0, :, :, :3] + (1 - alpha[0]) * sample_sky(sky, world)
    color = (color @ affine.T + bias).clamp(0, 1)
    return {"rgb": color, "alpha": alpha[0, :, :, 0], "z_depth": rendered[0, :, :, 3], "rays": rays}
