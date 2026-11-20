"""Download selected ZIP members through HTTP ranges, with an explicit size ceiling."""

import argparse
import json
import zipfile
from pathlib import Path

from .config import CAMERAS


def main():
    from physical_ai_av import PhysicalAIAVDatasetInterface
    from physical_ai_av.f4d import F4DDatasetInterface

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/pai-small"))
    parser.add_argument("--train-clips", type=int, default=4)
    parser.add_argument("--val-clips", type=int, default=1)
    parser.add_argument("--test-clips", type=int, default=0)
    parser.add_argument("--max-gb", type=float, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    previous = (
        json.loads((args.output / "manifest.json").read_text()) if (args.output / "manifest.json").exists() else {}
    )
    source = PhysicalAIAVDatasetInterface(
        revision=previous.get("pai_revision"),
        cache_dir=args.output / "hf-cache",
        confirm_download_threshold_gb=float("inf"),
    )
    benchmark = F4DDatasetInterface(
        revision=previous.get("f4d_revision"), pai_source=source, cache_dir=args.output / "hf-cache"
    )
    features = list(CAMERAS) + [
        "lidar_top_360fov",
        "egomotion.offline",
        "obstacle.offline",
        "camera_intrinsics.offline",
        "sensor_extrinsics.offline",
    ]
    presence = source.feature_presence.reindex(columns=features, fill_value=False).all(axis=1)
    # Keep every published F4D benchmark clip outside training and validation.
    candidates = source.clip_index.loc[
        presence & ~source.clip_index.index.isin(benchmark.clip_index.index)
    ].sort_values("chunk")
    if "split" not in candidates:
        raise ValueError(
            "PAI revision has no official split labels; supply a revision containing splits/default.parquet"
        )
    selected = {}
    for split, amount in (("train", args.train_clips), ("val", args.val_clips)):
        names = {"train", "training"} if split == "train" else {"val", "validation"}
        available = candidates[candidates["split"].astype(str).str.lower().isin(names)]
        if len(available) < amount:
            raise ValueError(f"Need {amount} {split} clips; available split values: {candidates['split'].unique()}")
        selected[split] = list(available.index[:amount])
    available_test = benchmark.feature_presence[["depth", "occupancy"]].all(axis=1)
    selected["test"] = list(benchmark.clip_index.index[available_test][: args.test_clips])
    plan, estimated_bytes = [], 0
    for clip_id in selected["test"]:
        for feature in ("depth", "occupancy"):
            filename = benchmark._get_clip_feature_filename(clip_id, feature)
            size = next(iter(benchmark.api.get_paths_info(paths=[filename], **benchmark.repo_snapshot_info))).size
            estimated_bytes += size
    for split, ids in selected.items():
        for clip_id in ids:
            for feature in features:
                # Calibration is small chunk-level Parquet; copy just this clip into a normalized JSON at export.
                filename = source._get_clip_feature_filename(clip_id, feature)
                if filename.endswith(".zip"):
                    members = source.features.get_clip_files_in_zip(clip_id, feature)
                    wanted = {k: v for k, v in members.items() if k in {"video", "frame_timestamps"}}
                    if feature not in CAMERAS:
                        wanted = members
                    with source.open_file(filename, maybe_stream=True) as stream, zipfile.ZipFile(stream) as archive:
                        size = sum(archive.getinfo(name).file_size for name in wanted.values())
                    estimated_bytes += size
                    plan.append(
                        {"split": split, "clip_id": clip_id, "feature": feature, "members": list(wanted), "bytes": size}
                    )
                else:
                    source.download_file(filename)
    manifest = {
        "pai_revision": source.revision,
        "f4d_revision": benchmark.revision,
        "clips": selected,
        "features": features,
        "estimated_member_gb": estimated_bytes / 1024**3,
        "cache": str((args.output / "hf-cache").resolve()),
        "entries": plan,
    }
    (args.output / "download_plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "clips": selected,
                "extracted_GiB": estimated_bytes / 1024**3,
                "note": "Range reads and cache blocks add transfer overhead; no whole-chunk download requested.",
            },
            indent=2,
        ),
        flush=True,
    )
    if args.plan_only:
        return
    if estimated_bytes > args.max_gb * 1024**3:
        raise ValueError("Selected members exceed --max-gb. Reduce clip counts or explicitly increase the ceiling.")
    paths = previous.get("paths", {})
    for item in plan:
        clip_id, feature = item["clip_id"], item["feature"]
        cached = paths.get(clip_id, {}).get(feature, {})
        if all(member in cached and Path(cached[member]).exists() for member in item["members"]):
            print(f"Reusing {clip_id} {feature}", flush=True)
            continue
        result = source.get_clip_feature_paths(clip_id, feature, members=item["members"], maybe_stream=True)
        paths.setdefault(clip_id, {})[feature] = {k: str(v.resolve()) for k, v in result.items()}
        print(f"Downloaded {clip_id} {feature}", flush=True)
        manifest["paths"] = paths
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for clip_id in selected["test"]:
        benchmark.get_clip_feature_paths(clip_id, "depth", maybe_stream=True)
        benchmark.get_clip_feature_paths(clip_id, "occupancy", maybe_stream=True)
    for split, ids in selected.items():
        (args.output / f"{split}.txt").write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
    manifest["paths"] = paths
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Download finished. Next: python -m foundation4d.prepare --source " + str(args.output))


if __name__ == "__main__":
    main()
