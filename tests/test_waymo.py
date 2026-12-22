from types import SimpleNamespace

import numpy as np
import torch

from foundation4d.geometry import camera_rays, project
from foundation4d.losses import semantic_loss
from foundation4d.waymo import OPTICAL_TO_WAYMO, Camera


def test_waymo_optical_axes_and_resized_projection():
    camera = torch.tensor([[[120.0, 110.0, 90.0, 50.0, 192.0, 120.0]]])
    extrinsic = torch.tensor(OPTICAL_TO_WAYMO, dtype=torch.float32)[None, None]
    rays = camera_rays(camera, 12, 16)[0, 0]
    vehicle = rays @ extrinsic[0, 0, :3, :3].T
    grid, valid = project(vehicle.reshape(1, 192, 1, 3), camera, extrinsic)
    y, x = torch.meshgrid(torch.arange(12), torch.arange(16), indexing="ij")
    expected = torch.stack(((x + 0.5) / 8 - 1, (y + 0.5) / 6 - 1), -1)
    torch.testing.assert_close(grid.reshape_as(expected), expected)
    assert valid.all()
    assert not project(-vehicle.reshape(1, 192, 1, 3), camera, extrinsic)[1].any()


def test_depth_keeps_nearest_z_and_second_projection():
    calibration = SimpleNamespace(
        intrinsic=[10, 10, 4, 4, 0, 0, 0, 0, 0],
        width=8,
        height=8,
        extrinsic=SimpleNamespace(transform=np.eye(4).ravel()),
    )
    camera = Camera(calibration, 8)
    xyz = np.array([[10, 0, 0], [3, 0, 0], [-1, 0, 0]])
    pixels = np.array([[1, 4, 4, 0, 0, 0], [2, 6, 6, 1, 4, 4], [1, 3, 3, 0, 0, 0]])
    depth = camera.depth(xyz, pixels, 1, np.linalg.inv(camera.extrinsic))
    assert depth[4, 4] == 3 and np.count_nonzero(depth) == 1


def test_waymo_lane_marker_contributes_and_void_is_ignored():
    logits = torch.zeros(2, 28, requires_grad=True)
    loss = semantic_loss(logits, torch.tensor([20, 255]), ignore=255)
    loss.backward()
    assert logits.grad[0, 20] < 0 and not logits.grad[1].any()
