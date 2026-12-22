import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import Config
from .data import check_dataset
from .detection import decode_detection
from .geometry import interpolate_poses, inverse, pointmap
from .model import Foundation4D
from .video import optimize_trajectory, track_objects


def read_window(directory, metadata, start, stop, config):
    images = []
    for index in range(start, stop):
        views = []
        for camera in metadata["cameras"]:
            with Image.open(directory / camera / f"{index:05d}.jpg") as image:
                views.append(
                    torch.from_numpy(np.array(image.convert("RGB").resize((config.image_size,) * 2)))
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
        images.append(torch.stack(views))
    frames = metadata["frames"][start:stop]
    return {
        "images": torch.stack(images)[None],
        "cameras": torch.tensor(metadata["camera_packs"], dtype=torch.float32)[None, None].expand(
            1, stop - start, -1, -1
        ),
        "extrinsics": torch.tensor(metadata["extrinsics"], dtype=torch.float32)[None],
        "times": torch.tensor([[frame["time_us"] / 1e6 for frame in frames]], dtype=torch.float64),
        "capture_times": torch.tensor([[frame["capture_us"] for frame in frames]], dtype=torch.float64) / 1e6,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description="Image-only sliding-window prediction, PGO, tracking and Gaussian export"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--gaussians", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 < args.overlap < args.window:
        parser.error("Require 0 < overlap < window")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = replace(Config(**checkpoint["config"]), pretrained_encoder=False)
    if args.gaussians and not config.scene_heads:
        parser.error("--gaussians requires a checkpoint with scene_heads enabled")
    model = Foundation4D(config).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    directory = args.data / "prepared" / args.clip
    metadata = json.loads((directory / "clip.json").read_text())
    check_dataset(metadata, config)
    count = len(metadata["frames"])
    times = np.array([frame["time_us"] / 1e6 for frame in metadata["frames"]])
    selected = {}
    factors = []
    start = 0
    while start < count:
        stop = min(count, start + args.window)
        batch = {k: v.to(args.device) for k, v in read_window(directory, metadata, start, stop, config).items()}
        output = model(batch)
        capture_ego = interpolate_poses(output["geometry"]["ego"], batch["times"], batch["capture_times"])
        camera_relation = inverse(capture_ego) @ output["geometry"]["camera_poses"]
        poses = output["geometry"]["ego"][0].cpu().numpy()
        detections = decode_detection(output["detection"], config.queries, args.score)
        for local, index in enumerate(range(start, stop)):
            centrality = abs(local - (stop - start - 1) / 2)
            if index not in selected or centrality < selected[index]["centrality"]:
                selected[index] = {
                    "centrality": centrality,
                    "depth": output["geometry"]["depth"][0, local].cpu(),
                    "camera_relation": camera_relation[0, local].cpu(),
                    "semantic": output["geometry"]["semantics"][0, local].argmax(1).cpu(),
                    "detection": {k: v.cpu().numpy() for k, v in detections[local].items()},
                }
                if output["occupancy"]:
                    selected[index]["occupancy"] = {
                        k: v.cpu() for k, v in output["occupancy"][local].items() if k != "bev"
                    }
        for offset in (1, 2, 4, 8):
            for i in range(stop - start - offset):
                j = i + offset
                weight = 1 - 0.9 * ((i + j) / 2) / max(1, stop - start - 1)
                factors.append((start + i, start + j, np.linalg.inv(poses[i]) @ poses[j], weight))
        if stop == count:
            break
        start = stop - args.overlap
    poses = optimize_trajectory(times, factors)
    extrinsics = np.asarray(metadata["extrinsics"])
    if config.dataset == "waymo":
        poses = extrinsics[0] @ poses
    rig_poses = poses @ np.linalg.inv(extrinsics[0])
    frames = [selected[index]["detection"] for index in range(count)]
    tracks = track_objects(frames, times, rig_poses)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "trajectory.npz", times=times, ego_to_world=rig_poses)
    payload = {
        "clip_id": args.clip,
        "detection_classes": metadata.get("detection_classes"),
        "frames": [
            {
                "index": i,
                "time": float(times[i]),
                "tracks": tracks[i],
                "detections_rig": {k: v.tolist() for k, v in frames[i].items()},
            }
            for i in range(count)
        ],
    }
    (args.output / "tracks.json").write_text(json.dumps(payload), encoding="utf-8")
    for index in range(count):
        record = selected[index]
        capture = torch.tensor([[metadata["frames"][index]["capture_us"]]], dtype=torch.float64) / 1e6
        global_camera = (
            interpolate_poses(torch.tensor(poses, dtype=torch.float32)[None], torch.tensor(times)[None], capture)[0, 0]
            @ record["camera_relation"]
        )
        points, valid = pointmap(
            record["depth"], torch.tensor(metadata["camera_packs"], dtype=torch.float32), global_camera
        )
        arrays = dict(
            depth=record["depth"].numpy(),
            semantics=record["semantic"].numpy(),
            pointmap_world=points.numpy(),
            pointmap_valid=valid.numpy(),
            camera_to_world=global_camera.numpy(),
        )
        if "occupancy" in record:
            arrays.update(
                occupancy_binary=(record["occupancy"]["binary"][0].sigmoid() > 0.5).numpy(),
                occupancy_semantics=record["occupancy"]["semantic"][0].argmax(-1).numpy(),
            )
        np.savez_compressed(args.output / f"{index:05d}.npz", **arrays)
    if args.gaussians:
        from .gaussian import render

        start = 0
        while start < count:
            stop = min(count, start + args.window)
            batch = {k: v.to(args.device) for k, v in read_window(directory, metadata, start, stop, config).items()}
            camera_poses = (
                interpolate_poses(
                    torch.tensor(rig_poses, dtype=torch.float32, device=args.device)[None],
                    torch.tensor(times, device=args.device)[None],
                    batch["capture_times"],
                )
                @ batch["extrinsics"][:, None]
            )
            actors = []
            for index in range(start, stop):
                boxes = torch.tensor([row["box_world"] for row in tracks[index]], device=args.device).reshape(-1, 7)
                actors.append(
                    {
                        "boxes_world": boxes,
                        "track_ids": torch.tensor([row["track_id"] for row in tracks[index]], device=args.device),
                    }
                )
            output = model(batch, gaussians=True, occupancy=False, gaussian_poses=camera_poses, actors=[actors])
            gaussian = output["gaussian"]
            # Export the complete window's Gaussian attributes and ownership for external viewers/renderers.
            np.savez_compressed(
                args.output / f"gaussians_{start:05d}.npz",
                **{k: v.cpu().numpy() for k, v in gaussian["scenes"][0].items()},
                sky=gaussian["sky"][0].cpu().numpy(),
            )
            middle = (stop - start) // 2
            rendered = render(
                gaussian["scenes"][0],
                batch["cameras"][0, middle, 0],
                camera_poses[0, middle, 0],
                config.output_size,
                config.output_size,
                gaussian["sky"][0],
                gaussian["affine_matrix"][0, 0],
                gaussian["affine_bias"][0, 0],
                actors[middle],
            )
            Image.fromarray((rendered["rgb"].cpu().numpy().clip(0, 1) * 255).astype(np.uint8)).save(
                args.output / f"render_{start:05d}.png"
            )
            if stop == count:
                break
            start = stop - args.overlap
    print(f"Saved {count} frames to {args.output}")


if __name__ == "__main__":
    main()
