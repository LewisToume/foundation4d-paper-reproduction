"""Convert downloaded PAI clips to timestamped frames and motion-compensated LiDAR."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from .config import CAMERAS, DETECTION_CLASSES, Config


def poses_at(table, times):
    stamps = table["timestamp"].to_numpy(dtype=np.float64)
    times = np.clip(np.asarray(times), stamps[0], stamps[-1])
    rotations = Slerp(stamps, Rotation.from_quat(table[["qx", "qy", "qz", "qw"]].to_numpy()))(times).as_matrix()
    output = np.broadcast_to(np.eye(4), (*times.shape, 4, 4)).copy()
    output[..., :3, :3] = rotations
    output[..., :3, 3] = np.stack([np.interp(times, stamps, table[key]) for key in ("x", "y", "z")], -1)
    return output


def calibration_pack(row):
    if "model_parameters" in row:
        params = json.loads(row["model_parameters"])
        if "ftheta" not in str(row["model_type"]).lower():
            raise ValueError("Expected F-theta offline calibration")
        return np.asarray(
            [
                *params["principal_point"],
                *params["angle_to_pixeldist_poly"],
                *params["pixeldist_to_angle_poly"],
                *params["resolution"],
                *params.get("linear_cde", [1, 0, 0]),
                params["max_angle"],
            ],
            dtype=np.float32,
        )
    return np.asarray(
        [
            row["cx"],
            row["cy"],
            *[row[f"fw_poly_{i}"] for i in range(5)],
            0,
            *[row[f"bw_poly_{i}"] for i in range(5)],
            0,
            row["width"],
            row["height"],
            1,
            0,
            0,
            np.pi * 0.75,
        ],
        dtype=np.float32,
    )


def track_table(obstacles, ego):
    """Normalize explicit PAI anchor/rig label frames and retain stable numeric IDs."""
    normalized = []
    names = {name.lower(): i for i, name in enumerate(DETECTION_CLASSES)}
    identifiers = {value: i for i, value in enumerate(sorted(obstacles["track_id"].astype(str).unique()))}
    for row in obstacles.itertuples():
        label = str(row.label_class).lower()
        if label not in names:
            raise ValueError(f"Unmapped PAI class {row.label_class!r}")
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(
            [row.orientation_x, row.orientation_y, row.orientation_z, row.orientation_w]
        ).as_matrix()
        pose[:3, 3] = [row.center_x, row.center_y, row.center_z]
        frame = str(row.reference_frame).lower()
        if "rig" in frame:
            pose = poses_at(ego, np.array([row.reference_frame_timestamp_us]))[0] @ pose
        elif "anchor" not in frame and "world" not in frame:
            raise ValueError(f"Unknown cuboid reference frame {row.reference_frame!r}")
        normalized.append(
            {
                "time": int(row.timestamp_us),
                "id": identifiers[str(row.track_id)],
                "label": names[label],
                "pose": pose,
                "size": np.array([row.size_x, row.size_y, row.size_z]),
            }
        )
    return normalized


def actors_at(tracks, time):
    boxes, ids, labels, velocities, poses = [], [], [], [], []
    for identifier in sorted({row["id"] for row in tracks}):
        rows = sorted([row for row in tracks if row["id"] == identifier], key=lambda x: x["time"])
        stamps = np.array([r["time"] for r in rows])
        if time < stamps[0] or time > stamps[-1]:
            continue
        index = min(np.searchsorted(stamps, time), len(rows) - 1)
        first, second = rows[max(0, index - 1)], rows[index]
        dt = (second["time"] - first["time"]) / 1e6
        ratio = (time - first["time"]) / (second["time"] - first["time"]) if dt > 0 else 0
        pose = first["pose"].copy()
        if dt > 0:
            pose[:3, :3] = Slerp(
                [0, 1], Rotation.from_matrix(np.stack((first["pose"][:3, :3], second["pose"][:3, :3])))
            )([ratio]).as_matrix()[0]
        pose[:3, 3] = first["pose"][:3, 3] * (1 - ratio) + second["pose"][:3, 3] * ratio
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        boxes.append([*pose[:3, 3], *first["size"], yaw])
        ids.append(identifier)
        labels.append(first["label"])
        velocities.append((second["pose"][:3, 3] - first["pose"][:3, 3]) / dt if dt > 0 else np.zeros(3))
        poses.append(pose)
    return {
        "boxes_world": np.asarray(boxes, dtype=np.float32).reshape(-1, 7),
        "track_ids": np.asarray(ids, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int64),
        "velocity_world": np.asarray(velocities, dtype=np.float32).reshape(-1, 3),
        "poses": np.asarray(poses).reshape(-1, 4, 4),
    }


def main():
    import DracoPy
    from physical_ai_av import PhysicalAIAVDatasetInterface
    from physical_ai_av.video import SeekVideoReader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/pai-small"))
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument("--config", type=Path, default=Path("configs/3090.json"))
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.json").read_text())
    source = PhysicalAIAVDatasetInterface(revision=manifest["pai_revision"], cache_dir=manifest["cache"])
    for split, ids in manifest["clips"].items():
        for clip_id in ids:
            directory = args.source / "prepared" / clip_id
            directory.mkdir(parents=True, exist_ok=True)
            paths = manifest["paths"][clip_id]

            def parquet(feature):
                return pd.read_parquet(next(iter(paths[feature].values())))

            ego = parquet("egomotion.offline").sort_values("timestamp")
            obstacles = parquet("obstacle.offline")
            tracks = track_table(obstacles, ego)
            calibration = {}
            for feature in ("camera_intrinsics.offline", "sensor_extrinsics.offline"):
                filename = source._get_clip_feature_filename(clip_id, feature)
                calibration[feature] = pd.read_parquet(source.download_file(filename)).loc[clip_id]
            packs = np.stack([calibration_pack(calibration["camera_intrinsics.offline"].loc[c]) for c in CAMERAS])
            extrinsics = {}
            table = calibration["sensor_extrinsics.offline"]
            for sensor, row in table.iterrows():
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_quat(row[["qx", "qy", "qz", "qw"]].to_numpy()).as_matrix()
                pose[:3, 3] = row[["x", "y", "z"]]
                extrinsics[sensor] = pose
            videos = {
                camera: SeekVideoReader(
                    open(paths[camera]["video"], "rb"),
                    pd.read_parquet(paths[camera]["frame_timestamps"])["timestamp"].to_numpy(),
                )
                for camera in CAMERAS
            }
            start = max(0, ego["timestamp"].min(), max(video.timestamps.min() for video in videos.values()))
            stop = min(
                start + args.seconds * 1e6,
                ego["timestamp"].max(),
                min(video.timestamps.max() for video in videos.values()),
            )
            stamps = np.arange(start, stop, 1e6 / args.fps).astype(np.int64)
            actual = []
            for camera, video in videos.items():
                decoded, capture = video.decode_images_from_timestamps(stamps)
                actual.append(capture)
                for index, image in enumerate(decoded):
                    (directory / camera).mkdir(exist_ok=True)
                    Image.fromarray(image).resize((args.size, args.size)).save(
                        directory / camera / f"{index:05d}.jpg", quality=92
                    )
            capture = np.stack(actual, 1)
            clouds = []
            lidar = parquet("lidar_top_360fov")
            for row in lidar.itertuples():
                reference = int(row.reference_timestamp)
                if not start - 200000 <= reference <= stop + 200000:
                    continue
                pc = DracoPy.decode(row.draco_encoded_pointcloud)
                xyz = np.asarray(pc.points)[:: args.point_stride]
                attributes = {attr.get("name"): attr["data"] for attr in pc.attributes}
                if "timestamp" in attributes:
                    timestamps = np.asarray(attributes["timestamp"]).reshape(-1)[:: args.point_stride]
                else:
                    colors = np.asarray(pc.colors)[:: args.point_stride].astype(np.int64)
                    timestamps = reference + ((colors[:, 2] << 8) | colors[:, 1]) / 65535 * 210000 - 105000
                rig = xyz @ extrinsics["lidar_top_360fov"][:3, :3].T + extrinsics["lidar_top_360fov"][:3, 3]
                outside = ~((np.abs(rig[:, 0]) < 3) & (np.abs(rig[:, 1]) < 1.2) & (rig[:, 2] < 2))
                rig, timestamps = rig[outside], timestamps[outside]
                poses = poses_at(ego, timestamps)
                world = np.einsum("nij,nj->ni", poses[:, :3, :3], rig) + poses[:, :3, 3]
                actor = actors_at(tracks, reference)
                actor_ids = np.full(len(world), -1, dtype=np.int64)
                local = world.copy()
                for box, pose, identifier in zip(actor["boxes_world"], actor["poses"], actor["track_ids"]):
                    coordinates = (world - pose[:3, 3]) @ pose[:3, :3]
                    inside = (np.abs(coordinates) < box[3:6] / 2 + 0.1).all(-1)
                    actor_ids[inside] = identifier
                    local[inside] = coordinates[inside]
                clouds.append((reference, world.astype(np.float32), actor_ids, local.astype(np.float32)))
            frames = []
            for index, time in enumerate(stamps):
                ego_pose = poses_at(ego, np.array([time]))[0]
                actor = actors_at(tracks, time)
                world_points = []
                for reference, world, identifiers, local in clouds:
                    world_points.append(world[identifiers < 0])
                    if abs(reference - time) <= 500000:
                        for pose, identifier in zip(actor["poses"], actor["track_ids"]):
                            world_points.append(local[identifiers == identifier] @ pose[:3, :3].T + pose[:3, 3])
                cloud = np.concatenate(world_points) if world_points else np.empty((0, 3))
                rig = (cloud - ego_pose[:3, 3]) @ ego_pose[:3, :3]
                # Deduplicate at 10cm to bound repeated static surfaces.
                _, keep = np.unique(np.floor(rig / 0.1).astype(np.int32), axis=0, return_index=True)
                boxes = actor["boxes_world"].copy()
                boxes[:, :3] = (boxes[:, :3] - ego_pose[:3, 3]) @ ego_pose[:3, :3]
                boxes[:, 6] -= np.arctan2(ego_pose[1, 0], ego_pose[0, 0])
                velocity = actor["velocity_world"] @ ego_pose[:3, :3]
                nearest = min(clouds, key=lambda c: abs(c[0] - time))
                free_points = (nearest[1] - ego_pose[:3, 3]) @ ego_pose[:3, :3]
                np.savez_compressed(
                    directory / f"{index:05d}.npz",
                    points=rig[keep].astype(np.float32),
                    free_points=free_points.astype(np.float32),
                    boxes=boxes,
                    boxes_world=actor["boxes_world"],
                    labels=actor["labels"],
                    track_ids=actor["track_ids"],
                    velocity=velocity[:, :2],
                    camera_poses=poses_at(ego, capture[index]) @ np.stack([extrinsics[c] for c in CAMERAS]),
                    ego_pose=ego_pose,
                )
                frames.append({"index": index, "time_us": int(time), "capture_us": capture[index].tolist()})
            metadata = {
                "clip_id": clip_id,
                "split": split,
                "cameras": list(CAMERAS),
                "camera_packs": packs.tolist(),
                "extrinsics": np.stack([extrinsics[c] for c in CAMERAS]).tolist(),
                "frames": frames,
                "pai_revision": manifest["pai_revision"],
                "source": "PAI offline labels + motion-compensated LiDAR",
                "image_size": args.size,
                "lidar_point_stride": args.point_stride,
                "seconds": args.seconds,
                "lidar_origin": extrinsics["lidar_top_360fov"][:3, 3].tolist(),
            }
            (directory / "clip.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            if split == "test":
                from .official import import_labels

                import_labels(args.source, clip_id, Config.load(args.config))
            print(f"Prepared {clip_id}: {len(frames)} timestamps", flush=True)


if __name__ == "__main__":
    main()
