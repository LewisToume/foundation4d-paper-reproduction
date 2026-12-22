import json
from dataclasses import asdict, dataclass
from pathlib import Path

CAMERAS = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
)
DETECTION_CLASSES = (
    "Automobile",
    "Heavy_truck",
    "Bus",
    "Train_or_tram_car",
    "Other_vehicle",
    "Person",
    "Rider",
    "Trailer",
    "Protruding_object",
    "Trolley_bus",
    "Stroller",
    "Animal",
)
SEMANTIC_CLASSES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "egocar",
    "unknown",
)


@dataclass
class Config:
    dataset: str = "pai"
    camera_count: int = 6
    semantic_ignore: int = 20
    image_size: int = 1036
    output_size: int = 518
    patch: int = 14
    width: int = 1024
    encoder_depth: int = 24
    encoder_heads: int = 16
    encoder_name: str = "facebook/dinov2-large"
    pretrained_encoder: bool = True
    encoder_architecture: dict | None = None
    aggregate_layers: int = 16
    aggregate_heads: int = 16
    aggregate_grid: int = 37
    dense_channels: int = 256
    neck_channels: int = 256
    queries: int = 900
    detection_layers: int = 6
    detection_heads: int = 8
    sampling_points: int = 4
    denoising_groups: int = 5
    detection_classes: int = 12
    semantics: int = 21
    occupancy_classes: int = 21
    detection_roi: tuple = (-108, -108, -3, 150, 108, 5)
    occupancy_roi: tuple = (-20, -30, -3, 100, 30, 5)
    voxel_size: float = 0.2
    bev_grid: tuple = (75, 150)  # Y,X at 0.8 m, then x4 upsampling
    occupancy_layers: int = 2
    pillar_heights: int = 4
    bev_window: int = 5
    checkpointing: bool = True
    gs_stride: int = 1
    sky_resolution: int = 64
    reference_architecture: bool = False
    scene_heads: bool = True
    freeze_encoder: bool = False
    fpn_levels: int = 3
    pose_layers: int = 4
    pose_heads: int = 16
    pose_iterations: int = 4
    aggregate_rope_frequency: float = 100.0
    aggregate_qk_norm: bool = True
    detection_ffn_ratio: int = 2
    detection_dropout: float = 0.1

    @classmethod
    def load(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        parent = values.pop("extends", None)
        base = asdict(cls.load(Path(path).parent / parent)) if parent else {}
        base.update(values)
        return cls(**base)

    @property
    def occupancy_shape(self):
        return tuple(round((self.occupancy_roi[i + 3] - self.occupancy_roi[i]) / self.voxel_size) for i in range(3))
