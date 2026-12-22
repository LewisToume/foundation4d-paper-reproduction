"""Actual-config one-batch server check. Writes a JSON report, never a trained checkpoint."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from foundation4d.config import Config
from foundation4d.data import PreparedWindows, collate, to_device
from foundation4d.losses import perception_loss
from foundation4d.model import Foundation4D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/waymo-3090.json"))
    parser.add_argument("--gpu-render", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/server_smoke.json"))
    args = parser.parse_args()
    config = Config.load(args.config)
    if args.gpu_render and not config.scene_heads:
        parser.error("--gpu-render requires scene_heads")
    data = PreparedWindows(args.data, "train", config, window=2, render_targets=args.gpu_render)
    sample = to_device(collate([data[0]]), "cuda")
    model = Foundation4D(config).cuda().train()
    # Freeze image encoder in the first server check to fit a single 24GiB card.
    model.encoder.requires_grad_(False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            sample, gaussians=args.gpu_render, gaussian_poses=sample["camera_poses"], actors=sample["targets"]
        )
    losses = perception_loss(output, sample, config)
    if args.gpu_render:
        from foundation4d.render_loss import RenderingLoss

        renderer = RenderingLoss().cuda()
        losses["rendering"] = renderer(output, sample)
        losses["total"] = losses["total"] + 4 * losses["rendering"]
    losses["total"].backward()
    if not all(torch.isfinite(value) for value in losses.values()):
        raise FloatingPointError("Nonfinite server smoke loss")
    gradients = {}
    required = ["aggregator", "geometry", "detection"]
    if config.scene_heads:
        required.append("occupancy")
    if args.gpu_render:
        required.append("gaussian")
    for name in required:
        gradients[name] = float(
            sum(p.grad.float().square().sum() for p in getattr(model, name).parameters() if p.grad is not None)
        )
    if not all(value > 0 for value in gradients.values()):
        raise RuntimeError(f"Disconnected task gradient: {gradients}")
    report = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "config": asdict(config),
        "losses": {k: float(v.detach()) for k, v in losses.items()},
        "gradient_squared_norms": gradients,
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024**3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
