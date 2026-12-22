import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .geometry import inverse, matrix_quaternion, pointmap, project


def robust_mean(value):
    value = value.flatten().clamp(max=100)
    if value.numel() == 0:
        return value.sum()
    if len(value) > 100:
        value = value[value < torch.quantile(value.detach(), 0.98)]
    return value.mean() if len(value) else value.sum()


def confidence_loss(error, confidence):
    return robust_mean(error) + robust_mean(confidence * error - 0.2 * confidence.log())


def lovasz_gradient(labels):
    count = labels.sum()
    intersection = count - labels.cumsum(0)
    union = count + (1 - labels).cumsum(0)
    gradient = 1 - intersection / union.clamp_min(1)
    return torch.cat((gradient[:1], gradient[1:] - gradient[:-1]))


def lovasz_softmax(probabilities, labels):
    losses = []
    for cls in labels.unique():
        foreground = (labels == cls).float()
        errors = (foreground - probabilities[:, cls]).abs()
        errors, order = errors.sort(descending=True)
        losses.append(errors @ lovasz_gradient(foreground[order]))
    return torch.stack(losses).mean() if losses else probabilities.sum() * 0


def semantic_loss(logits, labels, axis=-1, ignore=20):
    classes = logits.shape[axis]
    logits = logits.movedim(axis, -1).reshape(-1, classes).float()
    labels = labels.reshape(-1)
    valid = (labels >= 0) & (labels < classes) & (labels != ignore)
    logits, labels = logits[valid], labels[valid]
    if not len(labels):
        return logits.sum() * 0
    ce = F.cross_entropy(logits, labels, label_smoothing=0.05)
    probabilities = logits.softmax(-1)
    target = F.one_hot(labels, classes).float()
    dice = (1 - (2 * (probabilities * target).sum(0) + 1) / (probabilities.sum(0) + target.sum(0) + 1)).mean()
    return ce + dice + lovasz_softmax(probabilities, labels)


def pose_error(predicted, target):
    actual, expected = inverse(predicted), inverse(target)
    translation = (actual[..., :3, 3] - expected[..., :3, 3]).abs().mean() / 40
    qa, qb = matrix_quaternion(actual[..., :3, :3]), matrix_quaternion(expected[..., :3, :3])
    quaternion = torch.minimum((qa - qb).abs().mean(-1), (qa + qb).abs().mean(-1)).mean()
    return translation + quaternion


def geometry_loss(prediction, batch, semantic_ignore=20):
    target = batch["depth"]
    valid = (target > 0) & torch.isfinite(target)
    depth = confidence_loss(
        (prediction["depth"][valid] - target[valid]).abs() / 40, prediction["depth_confidence"][valid]
    )
    target_points, ray_valid = pointmap(target, batch["cameras"], batch["camera_poses"])
    valid = valid & ray_valid
    points = confidence_loss(
        (prediction["aux_points"][valid] - target_points[valid]).norm(dim=-1) / 40,
        prediction["point_confidence"][valid],
    )
    rig = pose_error(prediction["rig"], batch["rig_targets"])
    ego = pose_error(prediction["ego"], batch["ego_reference"])
    relative = []
    for i in range(target.shape[1]):
        for j in range(i + 1, min(i + 5, target.shape[1])):
            actual = inverse(prediction["ego"][:, j]) @ prediction["ego"][:, i]
            expected = inverse(batch["ego_reference"][:, j]) @ batch["ego_reference"][:, i]
            relative.append(pose_error(inverse(actual), inverse(expected)))
    rel = torch.stack(relative).mean() if relative else ego * 0
    semantic = semantic_loss(prediction["semantics"], batch["semantics"], axis=3, ignore=semantic_ignore)
    return depth + points + 10 * rig + 10 * (ego + rel) + semantic


def focal(logits, targets):
    probability = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weight = torch.where(targets > 0, 0.25 * (1 - probability).square(), 0.75 * probability.square())
    return ce * weight


def encode_boxes(target):
    boxes = target["boxes"]
    return torch.cat(
        (boxes[:, :3], boxes[:, 3:6].log(), boxes[:, 6:7].sin(), boxes[:, 6:7].cos(), target["velocity"]), -1
    )


def detection_loss(output, targets, queries):
    total = output["layers"][0]["classes"].sum() * 0
    weights = total.new_tensor([1, 1, 1, 1, 1, 1, 1, 1, 0.2, 0.2])
    for layer in output["layers"]:
        logits, boxes = layer["classes"].float(), layer["boxes"].float()
        frame_losses = []
        for frame, target in enumerate(targets):
            expected = encode_boxes(target)
            labels = target["labels"]
            classification = torch.zeros_like(logits[frame, :queries])
            regression = boxes[frame].sum() * 0
            if len(labels):
                probability = logits[frame, :queries].sigmoid()
                positive = -0.25 * (1 - probability).square() * probability.clamp_min(1e-8).log()
                negative = -0.75 * probability.square() * (1 - probability).clamp_min(1e-8).log()
                masked_weights = weights * expected.isfinite()
                expected = expected.nan_to_num()
                delta = (boxes[frame, :queries, None] - expected[None]).abs() * masked_weights
                cost = 2 * (positive - negative)[:, labels] + 0.25 * delta.sum(-1)
                row, column = linear_sum_assignment(cost.detach().cpu().numpy())
                row = torch.as_tensor(row, device=boxes.device)
                column = torch.as_tensor(column, device=boxes.device)
                classification[row, labels[column]] = 1
                regression = ((boxes[frame, row] - expected[column]).abs() * masked_weights[column]).sum() / max(
                    len(labels), 1
                )
            frame_losses.append(
                2 * focal(logits[frame, :queries], classification).sum() / max(len(labels), 1) + 0.25 * regression
            )
        total = total + torch.stack(frame_losses).mean()
        if output["dn_assignments"]:
            frame, index, target_index, negative = torch.as_tensor(output["dn_assignments"], device=boxes.device).T
            offsets = torch.tensor([0] + [len(t["labels"]) for t in targets], device=boxes.device).cumsum(0)
            rows = offsets[frame] + target_index
            labels = torch.cat([t["labels"] for t in targets])[rows]
            expected = torch.cat([encode_boxes(t) for t in targets])[rows]
            dn_logits = logits[frame, queries + index]
            cls = F.one_hot(labels, dn_logits.shape[-1]).float() * (1 - negative[:, None])
            residual = (boxes[frame, queries + index] - expected.nan_to_num()).abs() * weights * expected.isfinite()
            total = total + (2 * focal(dn_logits, cls).sum(-1) + 0.25 * residual.sum(-1) * (1 - negative)).mean()
    return total


def projected_image_boxes(boxes, labels, cameras, extrinsics):
    signs = boxes.new_tensor(
        [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]]
    )
    offsets = signs[None] * boxes[:, None, 3:6] / 2
    cosine, sine = boxes[:, 6].cos(), boxes[:, 6].sin()
    x = offsets[..., 0] * cosine[:, None] - offsets[..., 1] * sine[:, None]
    y = offsets[..., 0] * sine[:, None] + offsets[..., 1] * cosine[:, None]
    corners = torch.stack((x, y, offsets[..., 2]), -1) + boxes[:, None, :3]
    grid, visible = project(corners[None], cameras, extrinsics)
    grid = (grid[0] + 1) / 2
    for view in range(cameras.shape[1]):
        for index in visible[0, view].any(-1).nonzero().flatten():
            corners = grid[view, index]
            yield view, labels[index], corners.amin(0).clamp(0, 1), corners.amax(0).clamp(0, 1)


def auxiliary_2d_loss(output, targets, cameras, extrinsics, classes):
    if output is None:
        return cameras.sum() * 0
    b, v, _, h, w = output.shape
    objectness = torch.zeros(b, v, h, w, device=output.device)
    loss = output.sum() * 0
    count = 0
    for batch, target in enumerate(targets):
        if "image_boxes" in target:
            rows = ((int(row[0]), row[1].long(), row[2:4], row[4:6]) for row in target["image_boxes"])
        else:
            rows = projected_image_boxes(
                target["boxes"], target["labels"], cameras[batch : batch + 1], extrinsics[batch : batch + 1]
            )
        for view, label, minimum, maximum in rows:
            if (maximum <= minimum).any():
                continue
            center = (minimum + maximum) / 2
            px, py = (center * center.new_tensor([w, h])).long().clamp_min(0)
            px, py = px.clamp(max=w - 1), py.clamp(max=h - 1)
            objectness[batch, view, py, px] = 1
            value = output[batch, view, :, py, px].float()
            target_cls = torch.zeros(classes, device=output.device)
            target_cls[label] = 1
            predicted = value[classes + 1 : classes + 5].sigmoid()
            expected = torch.cat((minimum, maximum))
            pred_min = torch.minimum(predicted[:2], predicted[2:])
            pred_max = torch.maximum(predicted[:2], predicted[2:])
            intersection = (torch.minimum(pred_max, maximum) - torch.maximum(pred_min, minimum)).clamp_min(0).prod()
            union = (pred_max - pred_min).prod() + (maximum - minimum).prod() - intersection
            iou = intersection / union.clamp_min(1e-6)
            loss = (
                loss + F.binary_cross_entropy_with_logits(value[:classes], target_cls) + F.l1_loss(predicted, expected)
            )
            loss = loss + 5 * (1 - iou.square()) + F.l1_loss(value[-2:].sigmoid(), center)
            count += 1
    obj_logits = output[:, :, classes].float()
    if "image_labeled" in targets[0]:
        mask = torch.stack([t["image_labeled"] for t in targets])
        obj_logits, objectness = obj_logits[mask], objectness[mask]
    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, objectness) if obj_logits.numel() else obj_logits.sum()
    return loss / max(count, 1) + obj_loss


def occupancy_loss(predictions, targets):
    values = []
    for prediction, target in zip(predictions, targets):
        binary = prediction["binary"][0].float()
        semantic = prediction["semantic"][0].float()
        occupied, free = target["occupied"], target["free"]
        cells = torch.cat((occupied, free))
        if not len(cells):
            values.append(binary.sum() * 0 + semantic.sum() * 0 + prediction["bev"].sum() * 0)
            continue
        x, y, z = cells.unbind(-1)
        truth = torch.cat(
            (torch.ones(len(occupied), device=binary.device), torch.zeros(len(free), device=binary.device))
        )
        logits = binary[x, y, z]
        error = 1 - logits * (truth * 2 - 1)
        sorted_error, order = error.sort(descending=True)
        lovasz = F.relu(sorted_error) @ lovasz_gradient(truth[order])
        loss = F.binary_cross_entropy_with_logits(logits, truth) + 0.1 * lovasz
        if len(occupied):
            x, y, z = occupied.unbind(-1)
            loss = loss + semantic_loss(semantic[x, y, z], target["occupancy_semantics"])
            # Select the topmost labeled voxel in each XY column.
            width = semantic.shape[1]
            order = z.argsort(descending=True)
            xy = (x * width + y)[order]
            _, indices = np.unique(xy.cpu().numpy(), return_index=True)
            keep = order[torch.as_tensor(indices, device=order.device)]
            loss = loss + 0.5 * semantic_loss(
                prediction["bev"][0, x[keep], y[keep]], target["occupancy_semantics"][keep]
            )
        values.append(loss)
    return torch.stack(values).mean()


def perception_loss(output, batch, config):
    targets = [frame for sequence in batch["targets"] for frame in sequence]
    losses = {
        "geometry": geometry_loss(output["geometry"], batch, config.semantic_ignore),
        "detection": detection_loss(output["detection"], targets, config.queries),
    }
    b, t, v = batch["images"].shape[:3]
    losses["detection"] = losses["detection"] + auxiliary_2d_loss(
        output["detection"]["aux2d"],
        targets,
        batch["cameras"].flatten(0, 1),
        batch["extrinsics"][:, None].expand(b, t, v, 4, 4).flatten(0, 1),
        config.detection_classes,
    )
    losses["total"] = losses["geometry"] + 0.1 * losses["detection"]
    if output["occupancy"]:
        losses["occupancy"] = occupancy_loss(output["occupancy"], targets)
        losses["total"] = losses["total"] + 0.2 * losses["occupancy"]
    return losses
