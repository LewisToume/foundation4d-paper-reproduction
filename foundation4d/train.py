"""Multi-stage Foundation4D training, DDP and sharded AdamW optimizer state."""

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .config import Config
from .data import PreparedWindows, collate, to_device
from .losses import perception_loss
from .model import Foundation4D


def configure_stage(model, stage):
    model.requires_grad_(True)
    if model.gaussian is not None and stage in ("perception", "temporal"):
        model.gaussian.requires_grad_(False)
    if model.config.freeze_encoder or stage in ("temporal", "gaussian", "joint"):
        model.encoder.requires_grad_(False)
    if stage == "gaussian":
        model.requires_grad_(False)
        model.gaussian.requires_grad_(True)


def save_checkpoint(path, model, optimizer, step, args, states):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(model.config),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "stage": args.stage,
            "arguments": vars(args)
            | {
                "config": str(args.config),
                "data": str(args.data),
                "output": str(args.output),
                "resume": str(args.resume) if args.resume else None,
                "initialize": str(args.initialize) if args.initialize else None,
            },
            "rng_states": states,
        },
        temporary,
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/waymo-3090.json"))
    parser.add_argument("--stage", choices=("perception", "temporal", "gaussian", "joint"), default="perception")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--validate-every", type=int, default=200)
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local}" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    config = Config.load(args.config)
    rendering = args.stage in ("gaussian", "joint")
    if rendering and not config.scene_heads:
        parser.error("Gaussian and joint stages require scene_heads. Use perception or temporal for GEO+DET.")
    dataset = PreparedWindows(args.data, "train", config, args.window, render_targets=rendering)
    validation = PreparedWindows(args.data, "val", config, args.window, render_targets=rendering)
    if {m[1]["clip_id"] for m in dataset.clips} & {m[1]["clip_id"] for m in validation.clips}:
        raise ValueError("Train and validation clips overlap")
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = Foundation4D(config)
    if args.initialize or args.resume:
        checkpoint = torch.load(args.initialize or args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        if args.stage == "gaussian" and args.initialize:
            model.gaussian.depth.load_state_dict(model.geometry.depth.state_dict())
    configure_stage(model, args.stage)
    model.to(device)
    learning_rate = args.lr or {"perception": 3e-4, "temporal": 3e-4, "gaussian": 1e-4, "joint": 1e-5}[args.stage]
    encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
    other_parameters = [
        p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("encoder.")
    ]
    groups = [{"params": other_parameters, "lr": learning_rate}]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": learning_rate / 10})
    if world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    start = 0
    if args.resume:
        if (
            asdict(Config(**checkpoint["config"])) != asdict(config)
            or checkpoint["stage"] != args.stage
            or len(checkpoint["rng_states"]) != world
        ):
            raise ValueError("Resume requires identical model, stage, and distributed world size")
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["step"]
        torch.set_rng_state(checkpoint["rng_states"][rank]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["rng_states"][rank]["cuda"], device)
    raw_model = model
    if world > 1:
        model = DistributedDataParallel(
            model, device_ids=[local] if device.type == "cuda" else None, find_unused_parameters=True
        )
    renderer = None
    if rendering:
        from .render_loss import RenderingLoss

        renderer = RenderingLoss().to(device)
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    warmup = min(500, max(1, args.steps // 10))
    iterator = None
    epoch = -1
    offset = start * args.accumulate
    for step in range(start, args.steps):
        model.train()
        if not any(p.requires_grad for p in raw_model.encoder.parameters()):
            raw_model.encoder.eval()
        ratio = min(1, (step + 1) / warmup)
        if args.stage in ("temporal", "joint"):
            ratio *= 0.5 * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, args.steps - warmup)))
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * ratio
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        for micro in range(args.accumulate):
            # Reconstruct exact deterministic sample order at resume, including a partially consumed epoch.
            sample_position = offset + (step - start) * args.accumulate + micro
            desired_epoch = sample_position // len(loader)
            if desired_epoch != epoch:
                epoch = desired_epoch
                sampler.set_epoch(epoch)
                iterator = iter(loader)
                for _ in range(sample_position % len(loader)):
                    next(iterator)
            batch = to_device(next(iterator), device)
            sync = model.no_sync() if world > 1 and micro + 1 < args.accumulate else nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(
                        batch,
                        gaussians=rendering,
                        occupancy=args.stage != "gaussian",
                        gaussian_poses=batch["camera_poses"] if rendering else None,
                        actors=batch["targets"] if rendering else None,
                    )
                if args.stage == "gaussian":
                    losses = {"rendering": renderer(output, batch)}
                    losses["total"] = losses["rendering"]
                else:
                    losses = perception_loss(output, batch, config)
                    if rendering:
                        losses["rendering"] = renderer(output, batch)
                        losses["total"] = losses["total"] + 4 * losses["rendering"]
                if not torch.isfinite(losses["total"]):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                (losses["total"] / args.accumulate).backward()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0) + value.detach().item() / args.accumulate
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        if rank == 0 and (step + 1) % 10 == 0:
            print(json.dumps({"stage": args.stage, "step": step + 1, "loss": totals}), flush=True)
            with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": step + 1, **totals}) + "\n")
        if (step + 1) % args.validate_every == 0 or step + 1 == args.steps:
            if rank == 0:
                from .evaluate import validate

                metrics = validate(raw_model, validation, device, max_windows=8)
                print(json.dumps({"step": step + 1, "validation": metrics}), flush=True)
                with (args.output / "validation.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": step + 1, **metrics}) + "\n")
            if world > 1:
                dist.barrier()
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            if world > 1:
                optimizer.consolidate_state_dict(to=0)
            state = {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, state)
            else:
                states[0] = state
            if rank == 0:
                save_checkpoint(args.output / "last.pt", raw_model, optimizer, step + 1, args, states)
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
