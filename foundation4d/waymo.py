"""Convert official Waymo Perception v1.4.3 individual TFRecords, one segment at a time."""

import argparse
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT")
CLASSES = ("vehicle", "pedestrian", "sign", "cyclist")
# Optical right/down/forward -> Waymo camera forward/left/up.
OPTICAL_TO_WAYMO = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def exposure_pose(image):
    from scipy.spatial.transform import Rotation

    time = (image.camera_trigger_time + image.camera_readout_done_time) / 2
    dt = time - image.pose_timestamp
    pose = matrix(image.pose)
    velocity = image.velocity
    pose[:3, 3] += dt * np.array([velocity.v_x, velocity.v_y, velocity.v_z])
    rotation = Rotation.from_rotvec(dt * np.array([velocity.w_x, velocity.w_y, velocity.w_z]))
    pose[:3, :3] = rotation.as_matrix() @ pose[:3, :3]
    return pose, round(time * 1e6)


def matrix(transform):
    return np.asarray(transform.transform, dtype=np.float64).reshape(4, 4)


class Camera:
    def __init__(self, calibration, size):
        fx, fy, cx, cy, *distortion = calibration.intrinsic
        # Waymo defines the origin at the pixel edge; OpenCV indexes pixel centers.
        cx, cy = cx - 0.5, cy - 0.5
        self.pack = [fx, fy, cx, cy, calibration.width, calibration.height]
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.distortion = np.array(distortion)
        self.extrinsic = matrix(calibration.extrinsic) @ OPTICAL_TO_WAYMO
        self.scale = np.array([size / calibration.width, size / calibration.height])
        out = self.K.copy()
        out[:2] *= self.scale[:, None]
        out[:2, 2] += (self.scale - 1) / 2
        self.maps = cv2.initUndistortRectifyMap(self.K, self.distortion, None, out, (size, size), cv2.CV_32FC1)
        self.size = size

    def rectify_xy(self, xy):
        ideal = cv2.undistortPoints(xy.astype(np.float64).reshape(-1, 1, 2), self.K, self.distortion, P=self.K)
        return (ideal.reshape(-1, 2) + 0.5) * self.scale

    def depth(self, xyz, projections, camera_id, lidar_to_optical):
        depth = np.full((self.size, self.size), np.inf, np.float32)
        for slot in projections.reshape(-1, 2, 3).transpose(1, 0, 2):
            mask = slot[:, 0] == camera_id
            if not mask.any():
                continue
            xy = np.floor(self.rectify_xy(slot[mask, 1:])).astype(np.int64)
            z = xyz[mask] @ lidar_to_optical[2, :3] + lidar_to_optical[2, 3]
            valid = (z > 0) & ((xy >= 0) & (xy < self.size)).all(1)
            np.minimum.at(depth, (xy[valid, 1], xy[valid, 0]), z[valid])
        depth[~np.isfinite(depth)] = 0
        return depth

    def save_image(self, image, path):
        raw = cv2.imdecode(np.frombuffer(image.image, np.uint8), cv2.IMREAD_COLOR)
        rectified = cv2.remap(raw, *self.maps, cv2.INTER_LINEAR)
        if not cv2.imwrite(str(path), rectified, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(f"Could not write {path}")
        annotation = image.camera_segmentation_label
        if not annotation.panoptic_label:
            return np.full((self.size, self.size), 255, np.uint8)
        raw = cv2.imdecode(np.frombuffer(annotation.panoptic_label, np.uint8), cv2.IMREAD_UNCHANGED)
        ids = raw // annotation.panoptic_label_divisor
        labels = np.where((ids >= 1) & (ids <= 28), ids - 1, 255).astype(np.uint8)
        return cv2.remap(labels, *self.maps, cv2.INTER_NEAREST, borderValue=255)

    def boxes2d(self, annotations, view):
        t = np.linspace(-0.5, 0.5, 17)
        edge = np.concatenate(
            [
                np.stack(pair, 1)
                for fixed in (np.full_like(t, -0.5), np.full_like(t, 0.5))
                for pair in ((t, fixed), (fixed, t))
            ]
        )
        for label in annotations:
            if label.type not in range(1, 5):
                continue
            box = label.box
            xy = edge * [box.length, box.width] + [box.center_x, box.center_y]
            uv = (self.rectify_xy(xy - 0.5) / self.size).clip(0, 1)
            lo, hi = uv.min(0), uv.max(0)
            if (hi > lo).all():
                yield [view, label.type - 1, *lo, *hi]


def transform_box(box, pose):
    center = pose[:3, :3] @ [box.center_x, box.center_y, box.center_z] + pose[:3, 3]
    heading = pose[:3, :3] @ [np.cos(box.heading), np.sin(box.heading), 0]
    return [*center, box.length, box.width, box.height, np.arctan2(heading[1], heading[0])]


def annotations(frame, ego_global, world_from_global, tracks, roi):
    frame_global = matrix(frame.pose)
    to_rig = np.linalg.solve(ego_global, frame_global)
    boxes, world, velocity, labels, ids = [], [], [], [], []
    for label in frame.laser_labels:
        if label.type not in range(1, 5) or label.most_visible_camera_name not in CAMERAS:
            continue
        if not label.HasField("camera_synced_box"):
            continue
        box = label.camera_synced_box
        rig_box = transform_box(box, to_rig)
        if np.any(np.less(rig_box[:3], roi[:3])) or np.any(np.greater(rig_box[:3], roi[3:])):
            continue
        boxes.append(rig_box)
        world.append(transform_box(box, world_from_global @ frame_global))
        labels.append(label.type - 1)
        ids.append(tracks.setdefault(label.id, len(tracks)))
        meta = label.metadata
        speed = [meta.speed_x, meta.speed_y, meta.speed_z]
        velocity.append(
            (speed @ ego_global[:3, :3])[:2]
            if meta.HasField("speed_x") and meta.HasField("speed_y")
            else [np.nan, np.nan]
        )
    return dict(
        boxes=np.asarray(boxes, np.float32).reshape(-1, 7),
        boxes_world=np.asarray(world, np.float32).reshape(-1, 7),
        velocity=np.asarray(velocity, np.float32).reshape(-1, 2),
        labels=np.asarray(labels, np.int64),
        track_ids=np.asarray(ids, np.int64),
    )


def convert(path, prepared, split, config, stride, limit):
    import tensorflow as tf
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.utils import frame_utils

    params = dict(
        dataset="waymo",
        split=split,
        source_file=path.name,
        stride=stride,
        max_frames=limit,
        image_size=config.output_size,
        detection_roi=list(config.detection_roi),
        format_version=1,
    )
    dataset = tf.data.TFRecordDataset(str(path)).as_numpy_iterator()
    frames, tracks = [], {}
    counts = {"depth_pixels": 0, "semantic_views": 0, "boxes3d": 0, "boxes2d": 0}
    with TemporaryDirectory(dir=prepared) as temporary:
        directory = Path(temporary) / "segment"
        for index, serialized in enumerate(islice(dataset, 0, None if limit is None else limit * stride, stride)):
            frame = dataset_pb2.Frame.FromString(serialized)
            images = {im.name: im for im in frame.images}
            exposures = {key: exposure_pose(im) for key, im in images.items()}
            ego_global = exposures[1][0]
            if not frames:
                identifier = frame.context.name
                final = prepared / identifier
                if final.exists():
                    existing = json.loads((final / "clip.json").read_text())
                    if any(existing.get(k) != v for k, v in params.items()):
                        raise ValueError(f"{identifier} already prepared with different options. Use a new --output.")
                    return identifier, existing["counts"]
                world_from_global = np.linalg.inv(ego_global)
                calibration = {c.name: c for c in frame.context.camera_calibrations}
                cameras = [Camera(calibration[i], config.output_size) for i in range(1, 6)]
                for name in CAMERAS:
                    (directory / name).mkdir(parents=True)
            if frame.context.name != identifier:
                raise ValueError(f"{path} contains more than one segment. Use individual_files.")
            ranges, projections, _, top_pose = frame_utils.parse_range_image_and_camera_projection(frame)
            clouds, pixels = frame_utils.convert_range_image_to_point_cloud(frame, ranges, projections, top_pose)
            xyz, pixels = np.concatenate(clouds), np.concatenate(pixels)
            labels2d = {item.name: item.labels for item in frame.camera_labels}
            poses, capture, depths, semantics, boxes2d = [], [], [], [], []
            for view, (name, cam) in enumerate(zip(CAMERAS, cameras)):
                key = view + 1
                im = images[key]
                vehicle, timestamp = exposures[key]
                global_pose = vehicle @ cam.extrinsic
                poses.append(world_from_global @ global_pose)
                capture.append(timestamp)
                depths.append(cam.depth(xyz, pixels, key, np.linalg.solve(global_pose, matrix(frame.pose))))
                semantics.append(cam.save_image(im, directory / name / f"{index:05d}.jpg"))
                boxes2d.extend(cam.boxes2d(labels2d.get(key, []), view))
            record = annotations(frame, ego_global, world_from_global, tracks, config.detection_roi)
            np.savez_compressed(
                directory / f"{index:05d}.npz",
                **record,
                ego_pose=world_from_global @ ego_global,
                camera_poses=poses,
                image_labeled=[i in labels2d for i in range(1, 6)],
                image_boxes=np.asarray(boxes2d, np.float32).reshape(-1, 6),
            )
            np.savez_compressed(
                directory / f"{index:05d}.labels.npz", depth=np.asarray(depths, np.float16), semantics=semantics
            )
            counts["depth_pixels"] += sum(np.count_nonzero(d) for d in depths)
            counts["semantic_views"] += sum(int((s != 255).any()) for s in semantics)
            counts["boxes3d"] += len(record["boxes"])
            counts["boxes2d"] += len(boxes2d)
            frames.append(dict(time_us=capture[0], capture_us=capture, frame_timestamp_micros=frame.timestamp_micros))
        if not frames:
            raise ValueError(f"No frames in {path}")
        metadata = dict(
            **params,
            clip_id=identifier,
            cameras=CAMERAS,
            detection_classes=CLASSES,
            frames=frames,
            camera_packs=[c.pack for c in cameras],
            extrinsics=[c.extrinsic.tolist() for c in cameras],
            track_id_map=tracks,
            counts=counts,
        )
        (directory / "clip.json").write_text(json.dumps(metadata))
        directory.rename(final)
    return identifier, counts


def main():
    from .config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/waymo-raw"))
    parser.add_argument("--output", type=Path, default=Path("data/waymo"))
    parser.add_argument("--config", type=Path, default=Path("configs/waymo-3090.json"))
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    config = Config.load(args.config)
    if config.dataset != "waymo" or args.stride < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Select a Waymo config and positive sampling options")
    prepared = args.output / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    for split, folder in (("train", "training"), ("val", "validation")):
        files = sorted((args.raw / folder).glob("*.tfrecord"))
        if not files:
            parser.error(f"No individual TFRecords in {args.raw / folder}")
        clips = []
        total_boxes = total_depth = total_semantics = 0
        for path in files:
            clip, counts = convert(path, prepared, split, config, args.stride, args.max_frames)
            clips.append(clip)
            total_boxes += counts["boxes3d"]
            total_depth += counts["depth_pixels"]
            total_semantics += counts["semantic_views"]
            print(split, clip, counts, flush=True)
        if not total_boxes or not total_depth:
            parser.error(
                f"{split}: found {total_boxes} synchronized boxes and {total_depth} depth pixels. Check release, split and sample length."
            )
        if not total_semantics:
            print(f"{split}: no camera panoptic labels in this subset; no semantic supervision.", flush=True)
        listing = args.output / f"{split}.txt"
        temporary = listing.with_suffix(".tmp")
        temporary.write_text("\n".join(clips) + "\n")
        temporary.replace(listing)


if __name__ == "__main__":
    main()
