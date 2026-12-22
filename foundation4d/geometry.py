import torch
from torch.nn import functional as F


def inverse(pose):
    rotation = pose[..., :3, :3].transpose(-1, -2)
    return transform(rotation, -(rotation @ pose[..., :3, 3:]).squeeze(-1))


def transform(rotation, translation):
    last = rotation.new_tensor([0, 0, 0, 1]).expand(*rotation.shape[:-2], 1, 4)
    return torch.cat((torch.cat((rotation, translation[..., None]), -1), last), -2)


def quaternion_matrix(quaternion):
    w, x, y, z = F.normalize(quaternion, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))


def matrix_quaternion(matrix):
    m = matrix
    diagonals = torch.stack(
        (
            1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2],
            1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ),
        -1,
    )
    roots = diagonals.clamp_min(1e-8).sqrt()
    candidates = torch.stack(
        (
            torch.stack(
                (
                    diagonals[..., 0],
                    m[..., 2, 1] - m[..., 1, 2],
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] - m[..., 0, 1],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 2, 1] - m[..., 1, 2],
                    diagonals[..., 1],
                    m[..., 1, 0] + m[..., 0, 1],
                    m[..., 0, 2] + m[..., 2, 0],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] + m[..., 0, 1],
                    diagonals[..., 2],
                    m[..., 2, 1] + m[..., 1, 2],
                ),
                -1,
            ),
            torch.stack(
                (
                    m[..., 1, 0] - m[..., 0, 1],
                    m[..., 2, 0] + m[..., 0, 2],
                    m[..., 2, 1] + m[..., 1, 2],
                    diagonals[..., 3],
                ),
                -1,
            ),
        ),
        -2,
    )
    candidates = candidates / (2 * roots[..., :, None].clamp_min(0.1))
    index = roots.argmax(-1)[..., None, None].expand(*roots.shape[:-1], 1, 4)
    q = F.normalize(candidates.gather(-2, index).squeeze(-2), dim=-1)
    return torch.where(q[..., :1] < 0, -q, q)


def interpolate_poses(poses, reference_times, capture_times):
    """Linear translation and shortest-arc SLERP, including endpoint extrapolation."""
    batch, count = reference_times.shape
    if count == 1:
        return poses[:, :1, None].expand(batch, capture_times.shape[1], capture_times.shape[2], 4, 4)
    upper = torch.searchsorted(reference_times.contiguous(), capture_times.flatten(1).contiguous()).clamp(1, count - 1)
    row = torch.arange(batch, device=poses.device)[:, None]
    ratio = (
        (capture_times.flatten(1) - reference_times[row, upper - 1])
        / (reference_times[row, upper] - reference_times[row, upper - 1])
    ).float()
    first, second = poses[row, upper - 1], poses[row, upper]
    qa, qb = matrix_quaternion(first[..., :3, :3]), matrix_quaternion(second[..., :3, :3])
    dot = (qa * qb).sum(-1, keepdim=True)
    qb = torch.where(dot < 0, -qb, qb)
    dot = dot.abs().clamp(max=1 - 1e-6)
    theta = dot.acos()
    r = ratio[..., None]
    spherical = ((1 - r) * theta).sin() / theta.sin() * qa + (r * theta).sin() / theta.sin() * qb
    quaternion = torch.where(dot > 0.999, torch.lerp(qa, qb, r), spherical)
    translation = torch.lerp(first[..., :3, 3], second[..., :3, 3], r)
    return transform(quaternion_matrix(quaternion), translation).reshape(*capture_times.shape, 4, 4)


def polynomial(coefficients, value):
    result = torch.zeros_like(value)
    for coefficient in coefficients.unbind(-1)[::-1]:
        result = result * value + coefficient
    return result


def camera_rays(camera, height, width):
    """Unit optical rays for rectified [fx,fy,cx,cy,W,H] or PAI F-theta calibrations."""
    yy, xx = torch.meshgrid(
        torch.arange(height, device=camera.device), torch.arange(width, device=camera.device), indexing="ij"
    )
    if camera.shape[-1] == 6:
        fx, fy, cx, cy, native_w, native_h = camera[..., None, None, :].unbind(-1)
        x = ((xx + 0.5) * native_w / width - 0.5 - cx) / fx
        y = ((yy + 0.5) * native_h / height - 0.5 - cy) / fy
        return F.normalize(torch.stack((x, y, torch.ones_like(x)), -1), dim=-1)
    px = (xx + 0.5) / width * camera[..., 14, None, None] - 0.5 - camera[..., 0, None, None]
    py = (yy + 0.5) / height * camera[..., 15, None, None] - 0.5 - camera[..., 1, None, None]
    c, d, e = (camera[..., i, None, None] for i in (16, 17, 18))
    px, py = (px - d * py) / (c - d * e), (c * py - e * px) / (c - d * e)
    radius = (px.square() + py.square()).clamp_min(1e-12).sqrt()
    theta = polynomial(camera[..., None, None, 8:14], radius)
    return torch.stack((theta.sin() * px / radius, theta.sin() * py / radius, theta.cos()), -1)


def project(points, cameras, extrinsics):
    """Rig points [B,Q,P,3] -> normalized grid [B,V,Q,P,2] and visibility."""
    c2r = extrinsics
    local = torch.einsum(
        "bvji,bvqpj->bvqpi", c2r[..., :3, :3], points[:, None] - c2r[..., :3, 3, None, None].movedim(-3, -1)
    )
    if cameras.shape[-1] == 6:
        fx, fy, cx, cy, width, height = cameras[:, :, None, None, :].unbind(-1)
        x, y, z = local.float().unbind(-1)
        u = fx * x / z.clamp_min(1e-4) + cx
        v = fy * y / z.clamp_min(1e-4) + cy
        grid = torch.stack((2 * (u + 0.5) / width - 1, 2 * (v + 0.5) / height - 1), -1)
        visible = (z > 1e-4) & (grid.abs() <= 1).all(-1)
        return torch.where(visible[..., None], grid, 2.0), visible
    radius = local[..., :2].square().sum(-1).clamp_min(1e-12).sqrt()
    theta = torch.atan2(radius, local[..., 2])
    distance = polynomial(cameras[:, :, None, None, 2:8], theta)
    a, b = distance * local[..., 0] / radius, distance * local[..., 1] / radius
    u = cameras[..., 0, None, None] + cameras[..., 16, None, None] * a + cameras[..., 17, None, None] * b
    v = cameras[..., 1, None, None] + cameras[..., 18, None, None] * a + b
    grid = torch.stack(
        (2 * (u + 0.5) / cameras[..., 14, None, None] - 1, 2 * (v + 0.5) / cameras[..., 15, None, None] - 1), -1
    )
    valid = (grid.abs() <= 1).all(-1) & (theta <= cameras[..., 19, None, None])
    return grid, valid


def pointmap(depth, cameras, poses):
    rays = camera_rays(cameras, *depth.shape[-2:])
    valid = rays[..., 2] > 1e-4
    points = rays * (depth / rays[..., 2].clamp_min(1e-4))[..., None]
    points = torch.einsum("...ij,...hwj->...hwi", poses[..., :3, :3], points) + poses[..., :3, 3, None, None].movedim(
        -3, -1
    )
    return points, valid
