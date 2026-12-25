"""Discrete-time Control Barrier Function (CBF) safety filter.

The filter sits between any policy and the environment:

    u_nom = policy(image)                      # BC, PPO-GAIL, ... (unchanged)
    u     = argmin ||u - u_nom||^2             # minimally-invasive correction
            s.t.  CBF constraint per obstacle  # discrete-time, see below
                  next position inside walls
                  ||u|| <= max_speed           # inscribed polygon, see below

Model (matches ``src.env.NavEnv`` exactly)
------------------------------------------
Single integrator with an Euler step of length ``dt``:

    p_{k+1} = p_k + u_k * dt
    c_{k+1} = c_k + v_k * dt          (obstacle centre, constant velocity v_k)

Barrier, one per obstacle i (distance form, *not* squared distance):

    h_i(p, c) = ||p - c_i|| - (r_i + robot_radius + margin + numerical_buffer)

``h_i >= 0`` means "not in collision with obstacle i (inflated by margin)".

Why the constraint is linear and still exact
--------------------------------------------
``h_i`` is a convex function of the relative position d = p - c (a norm minus a
constant). A convex function lies above its tangent plane, so with n = d/||d||

    h_i(k+1) = ||d_k + (u - v_i) dt|| - rho_i  >=  h_i(k) + n . (u - v_i) dt.

Therefore the *linear* constraint

    n . (u - v_i) dt  >=  -gamma * h_i(k)            (when h_i(k) >= 0)
    n . (u - v_i) dt  >=  -h_i(k)                    (when h_i(k) <  0, recovery)

is a *sufficient* condition for the discrete-time CBF condition
``h_i(k+1) >= (1 - gamma) h_i(k)`` (and for ``h_i(k+1) >= 0`` in recovery). No
linearisation error is ignored: the tangent bound is a true lower bound. See
``docs/CBF_SAFETY_FILTER.md`` for the full proposition and proof.

Speed limit
-----------
``||u|| <= u_max`` is a disc, which would make the problem a QCQP. We replace it
with the regular polygon *inscribed* in that disc (default 32 sides). This is
conservative (the polygon is a subset of the disc, max speed loss 0.5%), keeps
every constraint linear, and guarantees that the environment's own magnitude
clipping never alters the filtered action -- which would silently void the CBF
guarantee.

Solver
------
The decision variable is 2-D, so the QP is solved *exactly* by active-set
enumeration: the optimum of a strictly convex QP in R^2 with linear constraints
is either the unconstrained optimum, the projection onto one constraint line, or
the intersection of two constraint lines. All O(m^2) candidates are evaluated in
a vectorised way and the closest feasible one is returned. This is exact (no
solver tolerance), deterministic and dependency-free; a full filter call averages 0.4 ms
(runs/cbf_benchmark/timing.json). The test
suite cross-checks it against a brute-force search (and against OSQP when it is
installed).

Infeasibility
-------------
With static obstacles and the robot in the safe set, ``u = 0`` is always
feasible, so the hard QP cannot be infeasible. It *can* become infeasible with
moving obstacles (an obstacle driving into a robot pinned against a wall) or in
recovery mode. Then every obstacle constraint is relaxed by the *smallest common
slack* s* (found by bisection, units of m/s), and the QP is solved with the
relaxed constraints. Walls and the speed limit stay hard. Each such step is
reported with ``status == "relaxed"`` and counted in the benchmark; no safety is
claimed for those steps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CBFConfig:
    """Filter parameters. Geometry defaults mirror ``src.env.EnvConfig``."""

    gamma: float = 0.5  # DT-CBF rate in (0, 1]: allowed fractional decrease of h per step
    margin: float = 0.0  # extra inflation (world units), e.g. a perception error bound
    # Fixed numerical buffer added to every obstacle radius. Without it, a policy that
    # keeps pushing into an obstacle drives h -> 0 geometrically ((1-gamma)^k), and once
    # h is below the float32 resolution of the env state (~1e-6) rounding alone can
    # register a contact. 1 mm is negligible physically but far above that resolution.
    numerical_buffer: float = 1e-3
    max_speed: float = 1.0
    dt: float = 0.15
    robot_radius: float = 0.25
    world_size: float = 10.0
    speed_polygon_sides: int = 32
    enforce_walls: bool = True
    feasibility_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if self.margin < 0 or self.numerical_buffer < 0:
            raise ValueError("margin and numerical_buffer must be non-negative")
        if self.speed_polygon_sides < 8:
            raise ValueError("speed_polygon_sides must be at least 8")


@dataclass
class FilterResult:
    """Everything the benchmark logs about one filter call."""

    action: np.ndarray
    nominal: np.ndarray
    status: str  # "pass" (nominal kept) | "modified" | "relaxed" | "brake"
    barrier_values: np.ndarray  # h_i at the current state under the filter's geometry
    intervention: float  # ||action - nominal||
    slack: float = 0.0  # common relaxation applied when status == "relaxed"
    solve_time_ms: float = 0.0
    active_constraints: list[str] = field(default_factory=list)

    @property
    def min_barrier(self) -> float:
        return float(self.barrier_values.min()) if self.barrier_values.size else float("inf")


class CBFSafetyFilter:
    """Minimally-invasive discrete-time CBF filter for a 2-D single integrator."""

    def __init__(self, config: CBFConfig | None = None) -> None:
        self.config = config or CBFConfig()
        sides = self.config.speed_polygon_sides
        angles = np.arange(sides) * (2.0 * np.pi / sides)
        # Facet normals of the regular polygon inscribed in the speed disc:
        # a_k . u <= u_max * cos(pi / sides). Its vertices lie exactly on the disc.
        self._speed_normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self._speed_bound = self.config.max_speed * np.cos(np.pi / sides)

    # ------------------------------------------------------------------ public

    def barrier_values(
        self, robot_pos: np.ndarray, obstacles: np.ndarray, margin: float | None = None
    ) -> np.ndarray:
        """h_i = ||p - c_i|| - (r_i + robot_radius + margin + numerical_buffer)."""
        obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
        if len(obstacles) == 0:
            return np.empty(0)
        inflation = self.config.margin if margin is None else margin
        distance = np.linalg.norm(np.asarray(robot_pos, dtype=float) - obstacles[:, :2], axis=1)
        return distance - (obstacles[:, 2] + self.config.robot_radius + inflation + self.config.numerical_buffer)

    def __call__(
        self,
        nominal: np.ndarray,
        robot_pos: np.ndarray,
        obstacles: np.ndarray,
        obstacle_velocities: np.ndarray | None = None,
        margin: float | None = None,
    ) -> FilterResult:
        """Return the closest action to ``nominal`` that satisfies every constraint.

        Args:
            nominal: policy action, shape (2,), world units per second.
            robot_pos: current robot centre, shape (2,).
            obstacles: (n, 3) array of [x, y, radius] -- ground truth *or* estimates.
            obstacle_velocities: (n, 2) obstacle velocities (zeros if None).
            margin: overrides ``config.margin`` for this call.
        """
        start = time.perf_counter()
        nominal = np.asarray(nominal, dtype=float).reshape(2)
        robot_pos = np.asarray(robot_pos, dtype=float).reshape(2)
        obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 3)
        if obstacle_velocities is None:
            obstacle_velocities = np.zeros((len(obstacles), 2))
        obstacle_velocities = np.asarray(obstacle_velocities, dtype=float).reshape(-1, 2)
        if len(obstacle_velocities) != len(obstacles):
            raise ValueError("obstacle_velocities must have one row per obstacle")

        h = self.barrier_values(robot_pos, obstacles, margin)
        soft_G, soft_g, soft_names = self._obstacle_constraints(robot_pos, obstacles, obstacle_velocities, h)
        hard_G, hard_g, hard_names = self._hard_constraints(robot_pos)

        G = np.vstack([soft_G, hard_G])
        g = np.concatenate([soft_g, hard_g])
        names = soft_names + hard_names

        action = solve_2d_qp(nominal, G, g, self.config.feasibility_tolerance)
        status, slack = ("modified", 0.0)
        if action is None:
            # Hard set (walls + speed) is non-empty whenever the robot is inside the
            # walls, so a common slack on the obstacle rows always restores feasibility.
            slack = self._minimal_common_slack(soft_G, soft_g, hard_G, hard_g)
            if slack is None:
                action, status = np.zeros(2), "brake"
            else:
                relaxed_g = np.concatenate([soft_g + slack, hard_g])
                action = solve_2d_qp(nominal, G, relaxed_g, 1e-7)
                status = "relaxed" if action is not None else "brake"
                if action is None:
                    action = np.zeros(2)

        if status == "modified" and np.allclose(action, nominal, atol=1e-12):
            status = "pass"

        residual = row_dot(action, G)[0] - g
        active = [name for name, value in zip(names, residual) if value > -1e-7]
        return FilterResult(
            action=action,
            nominal=nominal,
            status=status,
            barrier_values=h,
            intervention=float(np.linalg.norm(action - nominal)),
            slack=float(slack or 0.0),
            solve_time_ms=(time.perf_counter() - start) * 1e3,
            active_constraints=active,
        )

    # ---------------------------------------------------------------- internals

    def _obstacle_constraints(
        self, robot_pos: np.ndarray, obstacles: np.ndarray, velocities: np.ndarray, h: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Rows of G u <= g encoding  n.(u - v) dt >= -gamma h  (or -h in recovery)."""
        if len(obstacles) == 0:
            return np.empty((0, 2)), np.empty(0), []
        offset = robot_pos - obstacles[:, :2]
        distance = np.linalg.norm(offset, axis=1)
        normals = offset / np.maximum(distance, 1e-9)[:, None]
        # Degenerate case (robot centre exactly on obstacle centre): any direction.
        normals[distance < 1e-9] = np.array([1.0, 0.0])
        decay = np.where(h >= 0.0, self.config.gamma * h, h)
        # n.u >= n.v - decay/dt   <=>   -n.u <= -(n.v) + decay/dt
        G = -normals
        g = -np.einsum("ij,ij->i", normals, velocities) + decay / self.config.dt
        return G, g, [f"obstacle_{i}" for i in range(len(obstacles))]

    def _hard_constraints(self, robot_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        rows = [self._speed_normals]
        bounds = [np.full(len(self._speed_normals), self._speed_bound)]
        names = [f"speed_{k}" for k in range(len(self._speed_normals))]
        if self.config.enforce_walls:
            # Keep p + u dt inside [R, W - R] so the env never has to clip the robot
            # position (clipping is a projection that can *reduce* obstacle clearance).
            low = self.config.robot_radius
            high = self.config.world_size - self.config.robot_radius
            dt = self.config.dt
            rows.append(np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
            bounds.append(
                np.maximum(
                    np.array(
                        [
                            (high - robot_pos[0]) / dt,
                            (robot_pos[0] - low) / dt,
                            (high - robot_pos[1]) / dt,
                            (robot_pos[1] - low) / dt,
                        ]
                    ),
                    0.0,
                )
            )
            names += ["wall_+x", "wall_-x", "wall_+y", "wall_-y"]
        return np.vstack(rows), np.concatenate(bounds), names

    def _minimal_common_slack(
        self, soft_G: np.ndarray, soft_g: np.ndarray, hard_G: np.ndarray, hard_g: np.ndarray
    ) -> float | None:
        """Smallest s >= 0 such that {G_soft u <= g_soft + s, G_hard u <= g_hard} is non-empty."""
        if not _is_feasible(hard_G, hard_g, 1e-9):
            return None
        G = np.vstack([soft_G, hard_G])
        low, high = 0.0, 1.0
        while not _is_feasible(G, np.concatenate([soft_g + high, hard_g]), 1e-9):
            high *= 2.0
            if high > 1e6:
                return None
        for _ in range(40):
            mid = 0.5 * (low + high)
            if _is_feasible(G, np.concatenate([soft_g + mid, hard_g]), 1e-9):
                high = mid
            else:
                low = mid
        return high


# ---------------------------------------------------------------------- solver


def row_dot(points: np.ndarray, G: np.ndarray) -> np.ndarray:
    """``points @ G.T`` for 2-D rows, written out explicitly.

    NumPy 2.0 with Apple's Accelerate BLAS emits spurious divide/overflow warnings
    from ``@`` on some machines; the explicit form is exact and just as fast here.
    """
    points = np.atleast_2d(points)
    return points[:, None, 0] * G[None, :, 0] + points[:, None, 1] * G[None, :, 1]


def _pairwise_vertices(G: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Intersections of every pair of constraint lines G_i u = g_i (non-parallel pairs)."""
    i, j = np.triu_indices(len(G), k=1)
    a, b = G[i], G[j]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    keep = np.abs(det) > 1e-12
    a, b, det = a[keep], b[keep], det[keep]
    gi, gj = g[i][keep], g[j][keep]
    x = (gi * b[:, 1] - gj * a[:, 1]) / det
    y = (a[:, 0] * gj - b[:, 0] * gi) / det
    vertices = np.stack([x, y], axis=1)
    # Nearly parallel lines meet far outside the (speed-bounded) feasible set.
    return vertices[np.all(np.abs(vertices) < 1e6, axis=1)]


def _is_feasible(G: np.ndarray, g: np.ndarray, tol: float) -> bool:
    """A bounded polygon {G u <= g} is non-empty iff one of its candidate vertices is feasible."""
    vertices = _pairwise_vertices(G, g)
    if len(vertices) == 0:
        return False
    return bool(np.any(np.all(row_dot(vertices, G) <= g + tol, axis=1)))


def solve_2d_qp(target: np.ndarray, G: np.ndarray, g: np.ndarray, tol: float = 1e-9) -> np.ndarray | None:
    """Exact solution of  min ||u - target||^2  s.t.  G u <= g  for u in R^2.

    Returns None if the feasible set is empty. Candidates: the target itself, its
    projection onto every constraint line, and every pairwise line intersection.
    The minimiser of a strictly convex QP is the projection of ``target`` onto the
    face of its active set; in R^2 that face is the whole plane (0 active), a line
    (1 active) or a point (2 active), so the minimiser is always a candidate.
    """
    target = np.asarray(target, dtype=float)
    if np.all(row_dot(target, G)[0] <= g + tol):
        return target.copy()
    norms_sq = np.einsum("ij,ij->i", G, G)
    projections = target[None, :] + ((g - row_dot(target, G)[0]) / norms_sq)[:, None] * G
    candidates = np.vstack([projections, _pairwise_vertices(G, g)])
    feasible = np.all(row_dot(candidates, G) <= g + tol, axis=1)
    if not np.any(feasible):
        return None
    candidates = candidates[feasible]
    best = np.argmin(np.einsum("ij,ij->i", candidates - target, candidates - target))
    return candidates[best]
