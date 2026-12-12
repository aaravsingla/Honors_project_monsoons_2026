"""Learned obstacle perception: 84x84 RGB image -> obstacle circles -> CBF constraints.

This module is what lets the CBF filter run from *pixels* instead of simulator
geometry. It is a small CenterNet-style detector (Zhou et al., 2019, "Objects as
Points"): a fully convolutional network predicts, on a 42x42 grid (stride 2),

    * a centre heatmap      -- probability that an obstacle centre falls in the cell
    * a sub-cell offset     -- where in the cell the centre is (removes grid quantisation)
    * a radius              -- obstacle radius in world units

Peaks of the heatmap (3x3 max-pool NMS + threshold) are decoded into
``[x, y, r]`` in world coordinates, i.e. exactly the ``obstacles`` array the CBF
filter consumes. Labels come from the simulator for free.

Design notes worth knowing in an interview:

* The detector is trained on *still* images with the robot drawn at random free
  positions (including touching distance), because the robot sprite is drawn on
  top of obstacles and partially occludes them exactly when the CBF matters most.
* The image itself quantises geometry: the renderer snaps centres and radii to
  integer pixels (1 px = 10/83 = 0.12 world units). Even a perfect detector has
  ~0.06 irreducible error per axis. The CBF margin must cover this.
* Velocities are not observable from one frame. ``ObstacleTracker`` associates
  detections across frames (greedy nearest neighbour with a gate) and fits a
  least-squares constant-velocity line over the last few positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import EnvConfig, NavEnv

STRIDE = 2


# ---------------------------------------------------------------- coordinates


def world_to_grid(xy: np.ndarray, config: EnvConfig, stride: int = STRIDE) -> np.ndarray:
    """World (x, y) -> continuous output-grid (col, row), same mapping as the renderer."""
    scale = (config.image_size - 1) / config.world_size
    col = xy[..., 0] * scale / stride
    row = (config.world_size - xy[..., 1]) * scale / stride
    return np.stack([col, row], axis=-1)


def grid_to_world(cr: np.ndarray, config: EnvConfig, stride: int = STRIDE) -> np.ndarray:
    scale = (config.image_size - 1) / config.world_size
    x = cr[..., 0] * stride / scale
    y = config.world_size - cr[..., 1] * stride / scale
    return np.stack([x, y], axis=-1)


# ---------------------------------------------------------------------- model


class ObstacleDetector(nn.Module):
    """Small fully convolutional CenterNet head (0.17M parameters)."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, width, 3, stride=STRIDE, padding=1), nn.ReLU(),  # 84 -> 42
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=4, dilation=4), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        )
        self.heatmap = nn.Conv2d(width, 1, 1)
        self.offset = nn.Conv2d(width, 2, 1)
        self.radius = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)  # prior p=0.1, standard CenterNet init

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        return {
            "heatmap": self.heatmap(features),  # logits
            "offset": torch.sigmoid(self.offset(features)),  # in [0, 1) of a cell
            "radius": F.softplus(self.radius(features)),
        }


# -------------------------------------------------------------------- targets


def make_targets(obstacles: np.ndarray, config: EnvConfig, grid: int = 42, sigma: float = 1.0) -> dict[str, np.ndarray]:
    """Gaussian centre heatmap + offset/radius regression targets at centre cells."""
    heatmap = np.zeros((grid, grid), dtype=np.float32)
    offset = np.zeros((2, grid, grid), dtype=np.float32)
    radius = np.zeros((grid, grid), dtype=np.float32)
    mask = np.zeros((grid, grid), dtype=np.float32)
    ys, xs = np.mgrid[0:grid, 0:grid]
    for x, y, r in obstacles:
        col, row = world_to_grid(np.array([x, y]), config)
        ci, ri = int(np.clip(np.floor(col), 0, grid - 1)), int(np.clip(np.floor(row), 0, grid - 1))
        gaussian = np.exp(-((xs - ci) ** 2 + (ys - ri) ** 2) / (2 * sigma**2))
        heatmap = np.maximum(heatmap, gaussian)
        offset[:, ri, ci] = (col - ci, row - ri)
        radius[ri, ci] = r
        mask[ri, ci] = 1.0
    return {"heatmap": heatmap.astype(np.float32), "offset": offset, "radius": radius, "mask": mask}


def detection_loss(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """CenterNet focal loss on the heatmap + L1 offset/radius losses at centre cells."""
    logits = outputs["heatmap"].squeeze(1)
    target = targets["heatmap"]
    prob = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    positive = target.eq(1.0).float()
    pos_loss = -torch.log(prob) * (1 - prob) ** 2 * positive
    neg_loss = -torch.log(1 - prob) * prob**2 * (1 - target) ** 4 * (1 - positive)
    num_pos = positive.sum().clamp(min=1.0)
    focal = (pos_loss.sum() + neg_loss.sum()) / num_pos

    mask = targets["mask"]
    denom = mask.sum().clamp(min=1.0)
    offset_l1 = (torch.abs(outputs["offset"] - targets["offset"]) * mask.unsqueeze(1)).sum() / denom
    radius_l1 = (torch.abs(outputs["radius"].squeeze(1) - targets["radius"]) * mask).sum() / denom
    total = focal + offset_l1 + 5.0 * radius_l1
    return {"total": total, "focal": focal, "offset": offset_l1, "radius": radius_l1}


# ------------------------------------------------------------------- decoding


@torch.no_grad()
def decode(outputs: dict[str, torch.Tensor], config: EnvConfig, threshold: float = 0.3, max_objects: int = 20) -> list[np.ndarray]:
    """Network outputs -> list (per image) of (n, 3) arrays of [x, y, r] in world units."""
    prob = torch.sigmoid(outputs["heatmap"])
    peaks = (prob == F.max_pool2d(prob, 3, stride=1, padding=1)) & (prob > threshold)
    results = []
    for b in range(prob.shape[0]):
        rows, cols = torch.nonzero(peaks[b, 0], as_tuple=True)
        if len(rows) > max_objects:
            order = torch.argsort(prob[b, 0, rows, cols], descending=True)[:max_objects]
            rows, cols = rows[order], cols[order]
        if len(rows) == 0:
            results.append(np.empty((0, 3), dtype=np.float32))
            continue
        off = outputs["offset"][b, :, rows, cols].T.cpu().numpy()
        rad = outputs["radius"][b, 0, rows, cols].cpu().numpy()
        grid_xy = np.stack([cols.cpu().numpy() + off[:, 0], rows.cpu().numpy() + off[:, 1]], axis=1)
        world = grid_to_world(grid_xy, config)
        results.append(np.column_stack([world, rad]).astype(np.float32))
    return results


def images_to_tensor(images: np.ndarray, device: torch.device | str = "cpu") -> torch.Tensor:
    """(B, H, W, 3) or (H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1]."""
    images = np.asarray(images)
    if images.ndim == 3:
        images = images[None]
    return torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().div(255.0).to(device)


class ObstaclePerception:
    """Inference wrapper: one RGB frame -> estimated obstacle array for the CBF."""

    def __init__(self, model: ObstacleDetector, config: EnvConfig | None = None, device: str | torch.device = "cpu", threshold: float = 0.3) -> None:
        self.model = model.to(device).eval()
        self.config = config or EnvConfig()
        self.device = torch.device(device)
        self.threshold = threshold

    @classmethod
    def from_checkpoint(cls, path, device: str | torch.device = "cpu") -> "ObstaclePerception":
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = ObstacleDetector(**checkpoint.get("model_config", {}))
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, device=device, threshold=float(checkpoint.get("threshold", 0.3)))

    @torch.no_grad()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        return decode(self.model(images_to_tensor(image, self.device)), self.config, self.threshold)[0]


# ------------------------------------------------------------------- matching


def match_detections(predicted: np.ndarray, truth: np.ndarray, gate: float = 0.6) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by centre distance (closest pairs first) within ``gate``."""
    if len(predicted) == 0 or len(truth) == 0:
        return []
    distance = np.linalg.norm(predicted[:, None, :2] - truth[None, :, :2], axis=2)
    pairs, used_p, used_t = [], set(), set()
    for flat in np.argsort(distance, axis=None):
        i, j = np.unravel_index(flat, distance.shape)
        if distance[i, j] > gate:
            break
        if i in used_p or j in used_t:
            continue
        pairs.append((int(i), int(j)))
        used_p.add(i)
        used_t.add(j)
    return pairs


# -------------------------------------------------------------------- tracker


@dataclass
class _Track:
    history: list[tuple[int, np.ndarray]]  # (frame index, [x, y, r])
    last_seen: int


class ObstacleTracker:
    """Constant-velocity tracker turning per-frame detections into (obstacles, velocities).

    Velocity = least-squares slope of the last ``window`` centre positions of each
    track. One frame cannot reveal motion, so a new track starts with velocity 0;
    that start-up error is part of the measured velocity-error bound.
    """

    def __init__(self, dt: float, gate: float = 0.6, window: int = 6, max_missed: int = 2) -> None:
        self.dt, self.gate, self.window, self.max_missed = dt, gate, window, max_missed
        self.tracks: list[_Track] = []
        self.frame = 0

    def reset(self) -> None:
        self.tracks, self.frame = [], 0

    def update(self, detections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        detections = np.asarray(detections, dtype=float).reshape(-1, 3)
        predicted = np.array([self._predict(t) for t in self.tracks]).reshape(-1, 3)
        pairs = match_detections(detections, predicted, self.gate)
        matched_d = {i for i, _ in pairs}
        for i, j in pairs:
            track = self.tracks[j]
            track.history = (track.history + [(self.frame, detections[i])])[-self.window:]
            track.last_seen = self.frame
        for i in range(len(detections)):
            if i not in matched_d:
                self.tracks.append(_Track(history=[(self.frame, detections[i])], last_seen=self.frame))
        self.tracks = [t for t in self.tracks if self.frame - t.last_seen <= self.max_missed]

        current = [t for t in self.tracks if t.last_seen == self.frame]
        obstacles = np.array([t.history[-1][1] for t in current]).reshape(-1, 3)
        velocities = np.array([self._velocity(t) for t in current]).reshape(-1, 2)
        self.frame += 1
        return obstacles, velocities

    def _velocity(self, track: _Track) -> np.ndarray:
        if len(track.history) < 2:
            return np.zeros(2)
        frames = np.array([f for f, _ in track.history], dtype=float) * self.dt
        centres = np.array([d[:2] for _, d in track.history])
        t = frames - frames.mean()
        return (t[:, None] * (centres - centres.mean(axis=0))).sum(axis=0) / (t**2).sum()

    def _predict(self, track: _Track) -> np.ndarray:
        frame, last = track.history[-1]
        centre = last[:2] + self._velocity(track) * self.dt * (self.frame - frame)
        return np.array([centre[0], centre[1], last[2]])


# ------------------------------------------------------------- data generation


def random_free_robot_position(env: NavEnv, rng: np.random.Generator) -> np.ndarray:
    """A robot position that is in bounds and not in collision (may be touching)."""
    low, high = env.config.robot_radius, env.config.world_size - env.config.robot_radius
    for _ in range(1000):
        candidate = rng.uniform(low, high, 2).astype(np.float32)
        if not env.in_collision(candidate):
            return candidate
    return env.robot_pos.copy()


def render_labelled_scene(
    env: NavEnv, seed: int, num_obstacles: int, near_obstacle_fraction: float = 0.5, shuffle_fraction: float = 0.3
) -> tuple[np.ndarray, np.ndarray]:
    """Render one training image with the robot at a random free position.

    Half of the samples put the robot just outside an obstacle (clearance 0-0.4)
    so that the occluded near-contact case is well represented. In
    ``shuffle_fraction`` of samples the obstacles are displaced at random, which
    produces the overlapping obstacles / obstacles over the goal that the static
    scene sampler never generates but moving obstacles do.
    """
    env.reset(seed=seed, num_obstacles=num_obstacles)
    rng = np.random.default_rng(seed + 7_919)
    if len(env.obstacles) and rng.uniform() < shuffle_fraction:
        radii = env.obstacles[:, 2:3]
        moved = env.obstacles[:, :2] + rng.uniform(-1.5, 1.5, (len(env.obstacles), 2))
        env.obstacles[:, :2] = np.clip(moved, radii, env.config.world_size - radii)
    if len(env.obstacles) and rng.uniform() < near_obstacle_fraction:
        x, y, r = env.obstacles[rng.integers(len(env.obstacles))]
        angle = rng.uniform(0, 2 * np.pi)
        distance = r + env.config.robot_radius + rng.uniform(0.0, 0.4) + 1e-3
        candidate = np.array([x + distance * np.cos(angle), y + distance * np.sin(angle)], dtype=np.float32)
        low, high = env.config.robot_radius, env.config.world_size - env.config.robot_radius
        if np.all(candidate >= low) and np.all(candidate <= high) and not env.in_collision(candidate):
            env.robot_pos = candidate
        else:
            env.robot_pos = random_free_robot_position(env, rng)
    else:
        env.robot_pos = random_free_robot_position(env, rng)
    return env.render_rgb(), env.obstacles.copy()
