import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import PreparedWindows, collate, to_device
from .detection import decode_detection
from .model import Foundation4D


@torch.inference_mode()
def validate(model, dataset, device, max_windows=None):
    model.eval()
    sums = {name: np.zeros(4) for name in ("all", "0-30m", "30-50m", "50m+")}
    confusion = np.zeros((model.config.occupancy_classes,) * 2, dtype=np.int64)
    centers = []
    seen = set()
    count = len(dataset) if max_windows is None else min(len(dataset), max_windows)
    for index in range(count):
        sample = dataset[index]
        batch = to_device(collate([sample]), device)
        output = model(batch)
        predicted = output["geometry"]["depth"][0].cpu().numpy()
        target = sample["depth"].numpy()
        detections = decode_detection(output["detection"], model.config.queries)
        for time, frame_index in enumerate(sample["frame_indices"]):
            key = (sample["clip_id"], frame_index)
            if key in seen:
                continue
            seen.add(key)
            valid = (target[time] > 0) & np.isfinite(target[time])
            masks = {
                "all": valid,
                "0-30m": valid & (target[time] < 30),
                "30-50m": valid & (target[time] >= 30) & (target[time] < 50),
                "50m+": valid & (target[time] >= 50),
            }
            for name, mask in masks.items():
                truth = target[time][mask]
                actual = predicted[time][mask]
                difference = actual - truth
                ratio = np.maximum(actual / np.maximum(truth, 1e-6), truth / np.maximum(actual, 1e-6))
                sums[name] += [
                    len(truth),
                    np.abs(difference / np.maximum(truth, 1e-6)).sum(),
                    (difference**2).sum(),
                    (ratio < 1.25).sum(),
                ]
            annotation = batch["targets"][0][time]
            if output["occupancy"] and len(annotation["occupied"]):
                cells = annotation["occupied"]
                x, y, z = cells.unbind(-1)
                pred = output["occupancy"][time]["semantic"][0, x, y, z].argmax(-1).cpu().numpy()
                truth = annotation["occupancy_semantics"].cpu().numpy()
                valid = (truth < model.config.occupancy_classes) & (truth != 20)
                bins = np.bincount(
                    truth[valid] * model.config.occupancy_classes + pred[valid], minlength=confusion.size
                )
                confusion += bins.reshape(confusion.shape)
            if len(annotation["boxes"]) and len(detections[time]["boxes"]):
                distance = torch.cdist(annotation["boxes"][:, :3], detections[time]["boxes"][:, :3])
                match = annotation["labels"][:, None] == detections[time]["labels"][None]
                distance = distance.masked_fill(~match, torch.inf)
                centers.extend(distance.min(-1).values.cpu().tolist())
            elif len(annotation["boxes"]):
                centers.extend([float("inf")] * len(annotation["boxes"]))
    depth = {
        name: {
            "pixels": int(v[0]),
            "AbsRel": float(v[1] / v[0]),
            "RMSE_m": float(np.sqrt(v[2] / v[0])),
            "delta1": float(v[3] / v[0]),
        }
        for name, v in sums.items()
        if v[0]
    }
    union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
    present = union > 0
    return {
        "dataset": model.config.dataset,
        "frames": len(seen),
        "depth": depth,
        "observed_occupied_semantic_mIoU": float((confusion.diagonal()[present] / union[present]).mean())
        if present.any()
        else None,
        "nearest_same_class_detection_recall_2m": float(np.mean(np.asarray(centers) < 2)) if centers else None,
        "protocol": (
            "Waymo validation: sparse camera Z-depth at projected LiDAR returns; diagnostic same-class center recall on camera-visible synchronized boxes (not official AP/APH)."
            if model.config.dataset == "waymo"
            else "Depth and observed occupied voxels; teacher semantics on train/val, released labels on test. "
            "Detection center recall is diagnostic."
            if model.config.scene_heads
            else "Metric Z-depth and diagnostic 2 m same-class detection center recall."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = replace(Config(**checkpoint["config"]), pretrained_encoder=False)
    model = Foundation4D(config).to(args.device)
    model.load_state_dict(checkpoint["model"])
    dataset = PreparedWindows(args.data, args.split, config, args.window)
    report = validate(model, dataset, torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
