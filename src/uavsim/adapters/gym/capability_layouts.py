"""Shared scene helpers for the planning scenarios (D-188, D-194, D-195): pillars, walls."""

from __future__ import annotations

import numpy as np

from uavsim.adapters.gym.deterministic_env import Landmark

# D-190: no green. The ground renders greenish grey and the VLM took it for a "green pillar"
# (a full-width box on the ground), which confounded the ordered visits; orange instead.
COLOURS = dict(red=(206, 44, 44), blue=(40, 85, 220), orange=(235, 130, 30),
               yellow=(225, 200, 40))
DWELL_S = 0.5
JITTER_M = 1.5
WALL_HALF_Z = 4.0  # 8 m walls, above the 7 m ceiling: no flying over
WALL_PIECE_M = 4.0  # the painter's renderer sorts whole boxes: short pieces draw in order


def at(x, y, z=3.0):
    return np.array([x, y, z], dtype=float)


def side(rng):
    """+1 or -1, from the seeded generator."""
    return 1 if rng.integers(2) else -1


def pillar(position, colour, target=False):
    return Landmark(position.copy(), f"{colour} pillar", is_target=target, color=COLOURS[colour])


def wall(env, start, end, thickness=0.4):
    """An axis-aligned 8 m wall from (x, y) start to end, in pieces of at most 4 m."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    length = float(np.linalg.norm(end - start))
    pieces = max(1, int(np.ceil(length / WALL_PIECE_M)))
    along = int(abs(end[1] - start[1]) > abs(end[0] - start[0]))
    for k in range(pieces):
        a = start + (end - start) * k / pieces
        b = start + (end - start) * (k + 1) / pieces
        half = [thickness / 2, thickness / 2, WALL_HALF_Z]
        half[along] = float(np.linalg.norm(b - a)) / 2 + thickness / 2
        env._box(at(*(a + b) / 2, WALL_HALF_Z), np.array(half))


def rays_blocked(origin, targets, centres, halves):
    """Exact segment-box test (slab method): (M,) True where any box cuts origin -> target.

    The parent's occlusion samples ten points per ray, which steps over walls thinner than
    a tenth of the ray (D-195: pillars showed through maze and room walls). Opt-in only.
    """
    if not len(centres) or not len(targets):
        return np.zeros(len(targets), dtype=bool)
    span = (targets - origin)[:, None, :]  # (M, 1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        near = (centres - halves - origin) / span  # (M, N, 3)
        far = (centres + halves - origin) / span
    enter = np.nanmax(np.minimum(near, far), axis=-1)
    leave = np.nanmin(np.maximum(near, far), axis=-1)
    return ((enter <= leave) & (leave >= 0) & (enter <= 1)).any(axis=1)
