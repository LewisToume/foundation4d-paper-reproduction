"""Import released F4D labels, retaining radial range semantics and unknown-space masks."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .geometry import camera_rays
from .label import voxel_labels


def import_labels(root, clip_id, config):
    from physical_ai_av import F4DDatasetInterface, PhysicalAIAVDatasetInterface

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    pai = PhysicalAIAVDatasetInterface(revision=manifest["pai_revision"], cache_dir=manifest["cache"])
    dataset = F4DDatasetInterface(revision=manifest["f4d_revision"], pai_source=pai, cache_dir=manifest["cache"])
    directory = root / "prepared" / clip_id
    metadata = json.loads((directory / "clip.json").read_text())
    depth_reader = dataset.get_clip_feature(clip_id, "depth", maybe_stream=True)
    occupancy_reader = dataset.get_clip_feature(clip_id, "occupancy", maybe_stream=True)
    cameras = torch.tensor(metadata["camera_packs"], dtype=torch.float32)
    rays = camera_rays(cameras, config.output_size, config.output_size).numpy()
    for frame in metadata["frames"]:
        depths = []
        for view, camera in enumerate(metadata["cameras"]):
            requested = frame["capture_us"][view]
            available = depth_reader.timestamps[camera]
            nearest = int(available[np.abs(available - requested).argmin()])
            if abs(nearest - requested) > 20000:
                raise ValueError(f"Official depth/image timestamp mismatch: {clip_id}/{camera}/{requested}")
            radial = depth_reader.get_frame(camera, timestamp_us=nearest).depth
            radial = F.interpolate(torch.tensor(radial)[None, None], (config.output_size,) * 2, mode="nearest")[
                0, 0
            ].numpy()
            depth = np.where(rays[view, ..., 2] > 0, radial * rays[view, ..., 2], 0)
            depths.append(depth)
        available = occupancy_reader.timestamps
        requested = frame["capture_us"][0]
        nearest = int(available[np.abs(available - requested).argmin()])
        if abs(nearest - requested) > 20000:
            raise ValueError("Official occupancy/image timestamps do not align")
        occupancy = occupancy_reader.get_frame(timestamp_us=nearest)
        occupied, semantic, _ = voxel_labels(
            occupancy.voxel_centers, occupancy.semantic_labels, occupancy.occupancy_probs, config
        )
        np.savez_compressed(
            directory / f"{frame['index']:05d}.labels.npz",
            depth=np.stack(depths).astype(np.float16),
            semantics=np.full((len(cameras), config.output_size, config.output_size), 255, dtype=np.uint8),
            occupied=occupied,
            occupancy_semantics=semantic.astype(np.uint8),
            free=np.empty((0, 3), dtype=np.int32),
        )
    depth_reader.close()
    occupancy_reader.close()
