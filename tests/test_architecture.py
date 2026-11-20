"""Small, random-weight checks intended to run on the server before training."""

import numpy as np
import pytest
import torch

from foundation4d.config import Config
from foundation4d.geometry import camera_rays, interpolate_poses, inverse, matrix_quaternion, project, quaternion_matrix
from foundation4d.label import voxel_labels
from foundation4d.losses import perception_loss
from foundation4d.model import Foundation4D
from foundation4d.video import optimize_trajectory


def make_batch(config, device="cpu"):
    b, t, v, n = 1, 3, 2, config.output_size
    camera = torch.tensor([13.5, 13.5, 0, 20, 0, 0, 0, 0, 0, 0.05, 0, 0, 0, 0, 28, 28, 1, 0, 0, 1.5], device=device)
    extrinsics = torch.eye(4, device=device).repeat(b, v, 1, 1)
    cameras = camera.repeat(b, t, v, 1)
    poses = torch.eye(4, device=device).repeat(b, t, v, 1, 1)
    poses[:, 1:, :, 0, 3] = torch.tensor([0.2, 0.4], device=device)[None, :, None]
    ego = poses[:, :, 0].clone()
    targets = []
    for time in range(t):
        targets.append(
            {
                "boxes": torch.tensor([[0, 0, 4, 2, 1, 1, 0]], dtype=torch.float32, device=device),
                "labels": torch.tensor([0], device=device),
                "velocity": torch.zeros(1, 2, device=device),
                "boxes_world": torch.tensor([[time * 0.2, 0, 4, 2, 1, 1, 0]], dtype=torch.float32, device=device),
                "track_ids": torch.tensor([1], device=device),
                "occupied": torch.tensor([[4, 4, 2], [5, 4, 2]], device=device),
                "free": torch.tensor([[4, 4, 0]], device=device),
                "occupancy_semantics": torch.tensor([13, 13], device=device),
            }
        )
    return {
        "images": torch.rand(b, t, v, 3, config.image_size, config.image_size, device=device),
        "cameras": cameras,
        "extrinsics": extrinsics,
        "times": torch.tensor([[0, 0.5, 1.0]], device=device, dtype=torch.float64),
        "capture_times": torch.tensor([[[0, 0.01], [0.5, 0.51], [1.0, 1.01]]], device=device, dtype=torch.float64),
        "depth": torch.full((b, t, v, n, n), 4.0, device=device),
        "semantics": torch.full((b, t, v, n, n), 13, device=device, dtype=torch.long),
        "camera_poses": poses,
        "ego_reference": ego,
        "rig_targets": extrinsics,
        "targets": [targets],
    }


def test_all_heads_backward():
    torch.set_num_threads(2)
    config = Config.load("configs/smoke.json")
    model = Foundation4D(config).train()
    batch = make_batch(config)
    output = model(batch, gaussians=True, gaussian_poses=batch["camera_poses"], actors=batch["targets"])
    losses = perception_loss(output, batch, config)
    gaussian = output["gaussian"]
    source = (
        gaussian["source_colors"].square().mean()
        + gaussian["sky"].square().mean()
        + gaussian["affine_matrix"].square().mean()
    )
    scene = gaussian["scenes"][0]
    attributes = sum(scene[name].square().mean() for name in ("means", "quaternions", "scales", "opacities", "normals"))
    (losses["total"] + source + attributes).backward()
    assert torch.isfinite(losses["total"])
    assert output["geometry"]["depth"].shape == (1, 3, 2, 8, 8)
    assert output["detection"]["dn_count"] > 0
    for name in ("encoder", "aggregator", "geometry", "detection", "occupancy", "gaussian"):
        gradients = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(value).all() for value in gradients), name
        assert sum(value.abs().sum() for value in gradients) > 0, name


def test_ftheta_roundtrip():
    config = Config.load("configs/smoke.json")
    batch = make_batch(config)
    cameras = batch["cameras"][:, 0]
    rays = camera_rays(cameras, 8, 8)
    grid, valid = project(rays[:, 0].reshape(1, 64, 1, 3) * 4, cameras, batch["extrinsics"])
    y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    expected = torch.stack(((x + 0.5) / 8 * 2 - 1, (y + 0.5) / 8 * 2 - 1), -1).reshape(64, 2)
    torch.testing.assert_close(grid[0, 0, :, 0], expected, atol=2e-5, rtol=1e-5)
    assert valid.all()


def test_quaternion_and_time_interpolation():
    q = torch.nn.functional.normalize(torch.randn(20, 4), dim=-1)
    rotation = quaternion_matrix(q)
    torch.testing.assert_close(quaternion_matrix(matrix_quaternion(rotation)), rotation, atol=1e-5, rtol=1e-5)
    poses = torch.eye(4).repeat(1, 2, 1, 1)
    poses[0, 1, 0, 3] = 2
    result = interpolate_poses(poses, torch.tensor([[0.0, 1.0]]), torch.tensor([[[0.5], [1.5]]]))
    torch.testing.assert_close(result[0, :, 0, 0, 3], torch.tensor([1.0, 3.0]))
    torch.testing.assert_close(inverse(poses) @ poses, torch.eye(4).expand_as(poses))


def test_unknown_space_preserved():
    config = Config.load("configs/smoke.json")
    occupied, semantic, free = voxel_labels(np.array([[0.0, 0.0, 1.0]]), np.array([13]), np.array([1.0]), config)
    assert len(occupied) == 1 and semantic[0] == 13
    assert len(free) == 0


def test_two_stage_pose_graph():
    poses = np.repeat(np.eye(4)[None], 4, 0)
    poses[:, 0, 3] = np.arange(4)
    factors = [(i, j, np.linalg.inv(poses[i]) @ poses[j], 1.0) for i, j in ((0, 1), (1, 2), (2, 3), (0, 2))]
    actual = optimize_trajectory(np.arange(4, dtype=float), factors)
    np.testing.assert_allclose(actual, poses, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA F-theta rasterizer check runs on server GPU")
def test_cuda_gaussian_renderer():
    from foundation4d.gaussian import render

    config = Config.load("configs/smoke.json")
    batch = make_batch(config, "cuda")
    scene = {
        "means": torch.tensor([[0.0, 0.0, 4.0]], device="cuda", requires_grad=True),
        "quaternions": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
        "scales": torch.full((1, 3), 0.2, device="cuda"),
        "colors": torch.tensor([[1.0, 0.3, 0.2]], device="cuda"),
        "opacities": torch.tensor([0.8], device="cuda"),
    }
    result = render(
        scene,
        batch["cameras"][0, 0, 0],
        torch.eye(4, device="cuda"),
        16,
        16,
        torch.zeros(6, 3, 8, 8, device="cuda"),
        torch.eye(3, device="cuda"),
        torch.zeros(3, device="cuda"),
    )
    result["rgb"].sum().backward()
    assert result["rgb"].shape == (16, 16, 3)
    assert torch.isfinite(scene["means"].grad).all()
