import torch
from torch import nn

from .backbone import Aggregator, ImageEncoder
from .detection import DetectionHead
from .gaussian import GaussianHead
from .geometry import interpolate_poses, inverse
from .heads import FeaturePyramid, GeometryHead, TopDownFeaturePyramid
from .occupancy import OccupancyHead


class Foundation4D(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = ImageEncoder(config)
        self.aggregator = Aggregator(config)
        self.geometry = GeometryHead(config)
        pyramid = TopDownFeaturePyramid if config.reference_architecture else FeaturePyramid
        self.pyramid = pyramid(config)
        self.detection = DetectionHead(config)
        self.occupancy = OccupancyHead(config) if config.scene_heads else None
        self.gaussian = GaussianHead(config, self.geometry.depth) if config.scene_heads else None

    def forward(self, batch, gaussians=False, occupancy=True, gaussian_poses=None, actors=None):
        images = batch["images"]
        b, t, v = images.shape[:3]
        raw = self.encoder(images.flatten(0, 2))
        shared = self.aggregator(raw.reshape(b, t, v, *raw.shape[1:]))
        with torch.autocast(images.device.type, enabled=False):
            shared_fp = {k: [x.float() for x in value] if k == "maps" else value.float() for k, value in shared.items()}
            geometry = self.geometry(shared_fp, batch["times"], batch["capture_times"])
        pyramid = self.pyramid(raw, shared["maps"])
        pyramid = [x.reshape(b * t, v, *x.shape[1:]) for x in pyramid]
        targets = [frame for sequence in batch["targets"] for frame in sequence] if "targets" in batch else None
        cameras = batch["cameras"].flatten(0, 1)
        extrinsics = batch["extrinsics"][:, None].expand(b, t, v, 4, 4).flatten(0, 1)
        if self.config.dataset == "waymo":
            # Bring each calibrated camera at capture time into the front-image vehicle frame.
            # Use predicted motion at both train and inference time.
            with torch.autocast(images.device.type, enabled=False):
                ego = geometry["ego"].detach()
                capture = interpolate_poses(ego, batch["times"], batch["capture_times"])
                anchor = batch["extrinsics"][:, None, :1]
                relative = anchor @ inverse(ego[:, :, None]) @ capture @ inverse(anchor)
                extrinsics = (relative @ batch["extrinsics"][:, None]).flatten(0, 1)
        detection = self.detection(pyramid, cameras, extrinsics, targets)
        # Dense occupancy is decoded one timestamp at a time, as in the paper runtime configuration.
        occ = []
        if occupancy and self.occupancy is not None:
            for index in range(b * t):
                occ.append(
                    self.occupancy(
                        [x[index : index + 1] for x in pyramid],
                        cameras[index : index + 1],
                        extrinsics[index : index + 1],
                    )
                )
        output = {"geometry": geometry, "detection": detection, "occupancy": occ}
        if gaussians:
            if self.gaussian is None:
                raise ValueError("Gaussian reconstruction requires a configuration with scene_heads enabled")
            with torch.autocast(images.device.type, enabled=False):
                output["gaussian"] = self.gaussian(
                    shared_fp,
                    images.float(),
                    batch["cameras"].float(),
                    geometry["camera_poses"] if gaussian_poses is None else gaussian_poses,
                    geometry["semantics"],
                    actors,
                )
        return output
