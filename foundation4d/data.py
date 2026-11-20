import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset


def tensor(value):
    return torch.from_numpy(np.asarray(value).copy())


class PAIWindows(Dataset):
    def __init__(self, root, split, config, window=4, step=1, render_targets=False):
        self.root = Path(root)
        self.config = config
        self.window = window
        self.render_targets = render_targets
        self.clips = []
        for identifier in (self.root / f"{split}.txt").read_text().split():
            directory = self.root / "prepared" / identifier
            metadata = json.loads((directory / "clip.json").read_text())
            provenance = json.loads((directory / "label_provenance.json").read_text()) if split != "test" else None
            if provenance is not None:
                original = provenance["config"]
                for name in ("occupancy_roi", "voxel_size", "occupancy_classes"):
                    if original[name] != json.loads(json.dumps(getattr(config, name))):
                        raise ValueError(f"Label/model geometry mismatch: {name}")
            self.clips.append((directory, metadata))
        self.indices = []
        span = window + 2 if render_targets else window
        for clip, (_, metadata) in enumerate(self.clips):
            self.indices.extend((clip, start) for start in range(0, len(metadata["frames"]) - span + 1, step))
        if not self.indices:
            raise ValueError(f"No {split} windows. Prepare more frames or use a shorter window")

    def __len__(self):
        return len(self.indices)

    def read_frame(self, directory, metadata, index):
        record = dict(np.load(directory / f"{index:05d}.npz"))
        labels = dict(np.load(directory / f"{index:05d}.labels.npz"))
        images = []
        for camera in metadata["cameras"]:
            with Image.open(directory / camera / f"{index:05d}.jpg") as image:
                images.append(
                    tensor(np.array(image.convert("RGB").resize((self.config.image_size,) * 2)))
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
        depth = tensor(labels["depth"]).float()
        semantics = tensor(labels["semantics"]).long()
        if depth.shape[-1] != self.config.output_size:
            depth = F.interpolate(depth[:, None], (self.config.output_size,) * 2, mode="nearest")[:, 0]
            semantics = F.interpolate(semantics[:, None].float(), (self.config.output_size,) * 2, mode="nearest")[
                :, 0
            ].long()
        frame = metadata["frames"][index]
        record.update(
            images=torch.stack(images),
            depth=depth,
            semantics=semantics,
            occupied=tensor(labels["occupied"]).long(),
            free=tensor(labels["free"]).long(),
            occupancy_semantics=tensor(labels["occupancy_semantics"]).long(),
            cameras=torch.tensor(metadata["camera_packs"], dtype=torch.float32),
            capture_times=torch.tensor(frame["capture_us"], dtype=torch.float64) / 1e6,
            time=torch.tensor(frame["time_us"] / 1e6, dtype=torch.float64),
        )
        for key in ("camera_poses", "ego_pose", "boxes", "boxes_world", "velocity", "labels", "track_ids"):
            record[key] = tensor(record[key])
        return record

    def __getitem__(self, index):
        clip, start = self.indices[index]
        directory, metadata = self.clips[clip]
        context = list(range(start, start + self.window))
        held_out = []
        if self.render_targets:
            context = list(range(start, start + self.window + 1))
            held_out = [context.pop(1), start + self.window + 1]
        frames = [self.read_frame(directory, metadata, i) for i in context]
        extrinsics = torch.tensor(metadata["extrinsics"], dtype=torch.float32)
        reference = frames[0]["ego_pose"].float() @ extrinsics[0]
        reference_inverse = torch.linalg.inv(reference)
        targets = []
        for frame in frames:
            frame["camera_poses"] = reference_inverse @ frame["camera_poses"].float()
            frame["ego_reference"] = reference_inverse @ frame["ego_pose"].float() @ extrinsics[0]
            boxes_world = frame["boxes_world"].float().clone()
            boxes_world[:, :3] = boxes_world[:, :3] @ reference_inverse[:3, :3].T + reference_inverse[:3, 3]
            boxes_world[:, 6] += torch.atan2(reference_inverse[1, 0], reference_inverse[0, 0])
            targets.append(
                {
                    "boxes": frame["boxes"].float(),
                    "labels": frame["labels"].long(),
                    "velocity": frame["velocity"].float(),
                    "boxes_world": boxes_world,
                    "track_ids": frame["track_ids"].long(),
                    "occupied": frame["occupied"],
                    "free": frame["free"],
                    "occupancy_semantics": frame["occupancy_semantics"],
                }
            )
        result = {
            name: torch.stack([frame[name] for frame in frames])
            for name in ("images", "depth", "semantics", "cameras", "capture_times", "camera_poses", "ego_reference")
        }
        result.update(
            times=torch.stack([frame["time"] for frame in frames]),
            extrinsics=extrinsics,
            rig_targets=torch.linalg.inv(extrinsics[:1]) @ extrinsics,
            targets=targets,
            clip_id=metadata["clip_id"],
            frame_indices=context,
        )
        if held_out:
            render_frames = []
            for i in held_out:
                frame = self.read_frame(directory, metadata, i)
                frame["camera_poses"] = reference_inverse @ frame["camera_poses"].float()
                boxes_world = frame["boxes_world"].float().clone()
                boxes_world[:, :3] = boxes_world[:, :3] @ reference_inverse[:3, :3].T + reference_inverse[:3, 3]
                boxes_world[:, 6] += torch.atan2(reference_inverse[1, 0], reference_inverse[0, 0])
                frame["boxes_world"] = boxes_world
                render_frames.append(frame)
            result["render_frames"] = render_frames
        return result


def collate(samples):
    return {
        name: torch.stack([sample[name] for sample in samples])
        if isinstance(samples[0][name], torch.Tensor)
        else [sample[name] for sample in samples]
        for name in samples[0]
    }


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [to_device(v, device) for v in value]
    return value
