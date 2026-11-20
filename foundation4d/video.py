"""Paper-style two-stage pose graph and offline velocity-aware object tracking."""

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def optimize_trajectory(times, factors, motion_weight=30):
    count = len(times)
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    if count == 1:
        return poses
    adjacent = {}
    for i, j, measurement, weight in factors:
        if j == i + 1 and (i not in adjacent or adjacent[i][1] < weight):
            adjacent[i] = (measurement, weight)
    for index in range(count - 1):
        poses[index + 1] = poses[index] @ adjacent[index][0]
    source = np.array([row[0] for row in factors])
    target = np.array([row[1] for row in factors])
    measurements = np.stack([row[2] for row in factors])
    weights = np.array([row[3] for row in factors])
    weights = weights / weights.sum()
    initial = poses[:, :3, :3].copy()

    def rotations(parameters):
        output = initial.copy()
        output[1:] = output[1:] @ Rotation.from_rotvec(parameters.reshape(-1, 3)).as_matrix()
        return output

    def rotation_residual(parameters):
        r = rotations(parameters)
        error = r[source].transpose(0, 2, 1) @ r[target] - measurements[:, :3, :3]
        return (np.sqrt(weights[:, None, None]) * error).ravel()

    sparsity = lil_matrix((9 * len(factors), 3 * (count - 1)), dtype=bool)
    for edge, (i, j, *_) in enumerate(factors):
        for node in (i, j):
            if node:
                sparsity[edge * 9 : (edge + 1) * 9, (node - 1) * 3 : node * 3] = True
    result = least_squares(rotation_residual, np.zeros(3 * (count - 1)), jac_sparsity=sparsity.tocsr(), max_nfev=60)
    rotation = rotations(result.x)
    rows = 3 * len(factors) + 3 * max(0, count - 2)
    matrix = lil_matrix((rows, 3 * (count - 1)))
    values = np.zeros(rows)
    for edge, (i, j, measurement, _) in enumerate(factors):
        scale = np.sqrt(weights[edge])
        for node, sign in ((i, -1), (j, 1)):
            if node:
                matrix[edge * 3 : (edge + 1) * 3, (node - 1) * 3 : node * 3] = scale * sign * np.eye(3)
        values[edge * 3 : (edge + 1) * 3] = scale * (rotation[i] @ measurement[:3, 3])
    if count > 2:
        dt = np.diff(times)
        scale = np.sqrt(motion_weight / (count - 2)) * np.median(dt)
        for index in range(1, count - 1):
            row = 3 * len(factors) + 3 * (index - 1)
            for node, coefficient in (
                (index - 1, 1 / dt[index - 1]),
                (index, -1 / dt[index - 1] - 1 / dt[index]),
                (index + 1, 1 / dt[index]),
            ):
                if node:
                    matrix[row : row + 3, (node - 1) * 3 : node * 3] = scale * coefficient * np.eye(3)
    from scipy.sparse.linalg import lsqr

    translation = lsqr(matrix.tocsr(), values, atol=1e-9, btol=1e-9)[0].reshape(-1, 3)
    poses[:, :3, :3] = rotation
    poses[1:, :3, 3] = translation
    return poses


def track_objects(frames, times, poses, short_lifetime=0.75, long_lifetime=3, distance_gate=5):
    tracks = []
    output = []
    next_id = 1
    for frame, time, pose in zip(frames, times, poses):
        boxes = frame["boxes"].copy()
        boxes[:, :3] = boxes[:, :3] @ pose[:3, :3].T + pose[:3, 3]
        boxes[:, 6] += np.arctan2(pose[1, 0], pose[0, 0])
        velocity = np.column_stack((frame["velocity"], np.zeros(len(boxes)))) @ pose[:3, :3].T
        observation = np.column_stack((boxes[:, :2], velocity[:, :2]))
        active = [track for track in tracks if time - track["time"] <= short_lifetime]
        costs = np.full((len(active), len(boxes)), 1e6)
        predictions = []
        for row, track in enumerate(active):
            dt = time - track["time"]
            transition = np.eye(4)
            transition[:2, 2:] = np.eye(2) * dt
            state = transition @ track["state"]
            covariance = transition @ track["covariance"] @ transition.T + np.diag([0.1, 0.1, 1, 1]) * max(dt, 0.001)
            predictions.append((state, covariance))
            distances = np.linalg.norm(boxes[:, :2] - state[:2], axis=-1)
            mask = (frame["labels"] == track["label"]) & (distances <= distance_gate)
            costs[row, mask] = distances[mask]
        rows, columns = linear_sum_assignment(costs)
        assigned = {}
        for row, column in zip(rows, columns):
            if costs[row, column] >= 1e6:
                continue
            track = active[row]
            state, covariance = predictions[row]
            gain = np.linalg.solve(covariance + np.diag([0.25, 0.25, 1, 1]), covariance).T
            track["state"] = state + gain @ (observation[column] - state)
            track["covariance"] = (np.eye(4) - gain) @ covariance
            track["time"] = time
            assigned[column] = track
        result = []
        for index, box in enumerate(boxes):
            if index not in assigned:
                track = {
                    "id": next_id,
                    "label": int(frame["labels"][index]),
                    "state": observation[index],
                    "covariance": np.diag([0.25, 0.25, 1, 1]),
                    "time": time,
                }
                tracks.append(track)
                next_id += 1
                assigned[index] = track
            track = assigned[index]
            result.append(
                {
                    "track_id": track["id"],
                    "label": track["label"],
                    "score": float(frame["scores"][index]),
                    "box_world": box.tolist(),
                    "velocity_world": velocity[index, :2].tolist(),
                    "relinked": False,
                }
            )
        output.append(result)
    segments = {}
    for index, frame in enumerate(output):
        for item in frame:
            segments.setdefault(item["track_id"], []).append((index, item))
    ids = sorted(segments)
    costs = np.full((len(ids), len(ids)), 1e6)
    for i, first_id in enumerate(ids):
        end_index, end = segments[first_id][-1]
        for j, second_id in enumerate(ids):
            start_index, start = segments[second_id][0]
            dt = times[start_index] - times[end_index]
            if 0 < dt <= long_lifetime and end["label"] == start["label"]:
                predicted = np.asarray(end["box_world"][:2]) + np.asarray(end["velocity_world"]) * dt
                error = np.linalg.norm(predicted - np.asarray(start["box_world"][:2]))
                if error <= distance_gate:
                    costs[i, j] = error
    rows, columns = linear_sum_assignment(costs)
    parents = {}
    for i, j in zip(rows, columns):
        if costs[i, j] < 1e6:
            parents[ids[j]] = ids[i]
            segments[ids[j]][0][1]["relinked"] = True
    combined = {}
    for identifier, segment in segments.items():
        root = identifier
        while root in parents:
            root = parents[root]
        for index, item in segment:
            item["track_id"] = root
            combined.setdefault(root, []).append((index, item))
    for segment in combined.values():
        segment.sort(key=lambda row: row[0])
        states = []
        covariances = []
        predicted = []
        transitions = []
        for position, (index, item) in enumerate(segment):
            measurement = np.r_[item["box_world"][:2], item["velocity_world"]]
            if position == 0:
                state, covariance = measurement, np.eye(4)
            else:
                dt = times[index] - times[segment[position - 1][0]]
                transition = np.eye(4)
                transition[:2, 2:] = dt * np.eye(2)
                state_pred = transition @ state
                covariance_pred = transition @ covariance @ transition.T + max(dt, 0.001) * np.diag([0.1, 0.1, 1, 1])
                predicted.append((state_pred, covariance_pred))
                transitions.append(transition)
                gain = np.linalg.solve(covariance_pred + np.diag([0.25, 0.25, 1, 1]), covariance_pred).T
                state = state_pred + gain @ (measurement - state_pred)
                covariance = (np.eye(4) - gain) @ covariance_pred
            states.append(state.copy())
            covariances.append(covariance.copy())
        for i in range(len(states) - 2, -1, -1):
            xp, pp = predicted[i]
            gain = np.linalg.solve(pp, transitions[i] @ covariances[i]).T
            states[i] = states[i] + gain @ (states[i + 1] - xp)
            covariances[i] = covariances[i] + gain @ (covariances[i + 1] - pp) @ gain.T
        dimensions = np.median([row[1]["box_world"][3:6] for row in segment], axis=0)
        yaw = np.unwrap([row[1]["box_world"][6] for row in segment])
        heights = np.array([row[1]["box_world"][2] for row in segment])
        for i, (_, item) in enumerate(segment):
            item["box_world"][:2] = states[i][:2].tolist()
            item["box_world"][2] = float(heights[max(0, i - 1) : i + 2].mean())
            item["box_world"][3:6] = dimensions.tolist()
            item["box_world"][6] = float(yaw[max(0, i - 1) : i + 2].mean())
            item["velocity_world"] = states[i][2:].tolist()
    return output
