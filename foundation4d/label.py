"""Offline semantic teacher and LiDAR-derived depth/observed occupancy labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .config import Config
from .geometry import project


def voxel_labels(points, semantics, confidence, config, free_points=None, origin=None):
    lower = np.asarray(config.occupancy_roi[:3])
    shape = np.asarray(config.occupancy_shape)
    coordinates = np.floor((points - lower) / config.voxel_size).astype(np.int32)
    valid = ((coordinates >= 0) & (coordinates < shape)).all(-1)
    xyz = coordinates[valid]
    labels = semantics[valid]
    confidence = confidence[valid]
    linear = np.ravel_multi_index(xyz.T, shape) if len(xyz) else np.empty(0, dtype=np.int64)
    # Highest-confidence observed surface supplies a voxel's class.
    order = np.argsort(-confidence)
    unique, keep = np.unique(linear[order], return_index=True)
    occupied = xyz[order[keep]]
    semantic = labels[order[keep]]
    free = np.empty((0, 3), dtype=np.int32)
    if free_points is not None and len(free_points):
        origin = np.zeros(3) if origin is None else origin
        free_chunks = []
        for endpoints in np.array_split(free_points[::4], max(1, len(free_points) // 1024)):
            lengths = np.linalg.norm(endpoints - origin, axis=-1)
            steps = np.arange(0, max(lengths.max(initial=0) - config.voxel_size, 0), config.voxel_size * 2)
            along = (
                origin + (endpoints - origin)[:, None] / np.maximum(lengths[:, None, None], 1e-6) * steps[None, :, None]
            )
            mask = steps[None] < lengths[:, None] - config.voxel_size
            cells = np.floor((along[mask] - lower) / config.voxel_size).astype(np.int32)
            free_chunks.append(cells[((cells >= 0) & (cells < shape)).all(-1)])
        if free_chunks:
            free = np.unique(np.concatenate(free_chunks), axis=0)
            free_index = np.ravel_multi_index(free.T, shape)
            free = free[~np.isin(free_index, unique)]
    return occupied, semantic, free


@torch.inference_mode()
def label_frame(points, cameras, extrinsics, semantic_logits, config, point_limit=500000):
    """Project aggregate surfaces with a range z-buffer and visibility-tested semantic votes."""
    n = config.output_size
    points = points[:point_limit]
    device = semantic_logits.device
    tensor = torch.as_tensor(points, device=device, dtype=torch.float32)
    grid, visible = project(tensor[None, :, None], cameras[None], extrinsics[None])
    grid, visible = grid[0, :, :, 0], visible[0, :, :, 0]
    cameras_to_rig = extrinsics
    local = torch.einsum(
        "vji,vnj->vni", cameras_to_rig[:, :3, :3], tensor[None] - cameras_to_rig[:, :3, 3, None].transpose(-1, -2)
    )
    ranges = local.norm(dim=-1)
    px = ((grid[..., 0] + 1) * n / 2).long().clamp(0, n - 1)
    py = ((grid[..., 1] + 1) * n / 2).long().clamp(0, n - 1)
    distances = torch.full((len(cameras), n * n), torch.inf, device=device)
    depth = torch.zeros(len(cameras), n, n, device=device)
    labels = torch.full((len(points),), 255, dtype=torch.long, device=device)
    confidence = torch.zeros(len(points), device=device)
    probability = semantic_logits.softmax(1)
    for view in range(len(cameras)):
        valid = visible[view] & torch.isfinite(ranges[view]) & (local[view, :, 2] > 0)
        linear = py[view] * n + px[view]
        distances[view].scatter_reduce_(0, linear[valid], ranges[view, valid], reduce="amin", include_self=True)
        supported = valid & (ranges[view] <= distances[view, linear] + 0.2)
        nearest_z = torch.full((n * n,), torch.inf, device=device)
        nearest_z.scatter_reduce_(0, linear[valid], local[view, valid, 2], reduce="amin", include_self=True)
        depth[view] = torch.where(torch.isfinite(nearest_z), nearest_z, 0).reshape(n, n)
        scores, classes = probability[view, :, py[view], px[view]].max(0)
        better = supported & (scores > confidence) & (scores >= 0.7) & (classes != 10)
        labels[better] = classes[better]
        confidence[better] = scores[better]
    occupied, semantic, free = voxel_labels(points, labels.cpu().numpy(), confidence.cpu().numpy(), config)
    return depth.cpu().numpy(), occupied, semantic


def main():
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/pai-small"))
    parser.add_argument("--config", type=Path, default=Path("configs/3090.json"))
    parser.add_argument("--teacher", default="nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = Config.load(args.config)
    processor = AutoImageProcessor.from_pretrained(args.teacher)
    teacher = SegformerForSemanticSegmentation.from_pretrained(args.teacher).to(args.device).eval()
    manifest = json.loads((args.source / "manifest.json").read_text())
    for split in ("train", "val"):
        for clip_id in manifest["clips"][split]:
            directory = args.source / "prepared" / clip_id
            meta = json.loads((directory / "clip.json").read_text())
            cameras = torch.tensor(meta["camera_packs"], device=args.device)
            for frame in meta["frames"]:
                index = frame["index"]
                output = directory / f"{index:05d}.labels.npz"
                if output.exists():
                    continue
                images = [Image.open(directory / c / f"{index:05d}.jpg").convert("RGB") for c in meta["cameras"]]
                logits = []
                for image in images:
                    inputs = processor(images=image, return_tensors="pt").to(args.device)
                    with torch.inference_mode():
                        logits.append(
                            F.interpolate(
                                teacher(**inputs).logits.float(),
                                (config.output_size, config.output_size),
                                mode="bilinear",
                                align_corners=False,
                            )[0]
                        )
                logits = torch.stack(logits)
                probabilities = logits.softmax(1)
                confidence, semantic = probabilities.max(1)
                semantic = semantic.masked_fill(confidence < 0.7, 255)
                record = np.load(directory / f"{index:05d}.npz")
                # Project each asynchronous view from this frame's rig into that camera's capture pose.
                c2r = np.linalg.inv(record["ego_pose"])[None] @ record["camera_poses"]
                depth, occupied, classes = label_frame(
                    record["points"],
                    cameras,
                    torch.as_tensor(c2r, device=args.device, dtype=torch.float32),
                    logits,
                    config,
                )
                _, _, free = voxel_labels(
                    record["points"],
                    np.full(len(record["points"]), 255),
                    np.zeros(len(record["points"])),
                    config,
                    record["free_points"],
                    np.asarray(meta["lidar_origin"]),
                )
                free_linear = np.ravel_multi_index(free.T, config.occupancy_shape)
                occupied_linear = np.ravel_multi_index(occupied.T, config.occupancy_shape)
                free = free[~np.isin(free_linear, occupied_linear)]
                temporary = output.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        depth=depth.astype(np.float16),
                        semantics=semantic.cpu().numpy().astype(np.uint8),
                        occupied=occupied,
                        occupancy_semantics=classes.astype(np.uint8),
                        free=free,
                    )
                temporary.replace(output)
                print(f"Labeled {clip_id}/{index:05d}", flush=True)
            (directory / "label_provenance.json").write_text(
                json.dumps(
                    {
                        "semantic_teacher": args.teacher,
                        "teacher_revision": teacher.config._commit_hash,
                        "threshold": 0.7,
                        "depth": "motion-compensated PAI LiDAR projection",
                        "occupancy": "observed aggregate surfaces + teacher classes; free rays from nearest LiDAR scan",
                        "config": vars(config),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
