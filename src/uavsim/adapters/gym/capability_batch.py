"""D-195 first batch from docs/research/TASK_CATALOGUE_20261028.md: eight harder scenes.

Planning: an unordered set (the planner picks the order), a shortest tour (the order must be
the short one; scored against the brute-force optimum), a route blocked mid-mission (find the
other gap), and a patrol loop flown twice. Navigation: a seeded maze, a building of rooms with
the target in one of them, and a forest crossing (any collision fails). Moving target: catch
a marker that flees when the drone comes close. Scoring stays evaluator-only, as in D-188.
"""

from __future__ import annotations

import itertools

import numpy as np

from uavsim.adapters.gym.capability_ladder import D195, LEVELS, build_maze, ordered_cells, passages
from uavsim.adapters.gym.capability_layouts import (
    COLOURS,
    DWELL_S,
    JITTER_M,
    at,
    pillar,
    side,
    wall,
)
from uavsim.adapters.gym.deterministic_env import Landmark

BATCH_SCENARIOS = ("unordered_set", "shortest_tour", "blocked_route", "patrol", "maze",
                   "rooms", "forest", "drone_chase", *LEVELS)
FOUR = ("red", "blue", "orange", "yellow")
ROUTE_SLACK = 1.2  # shortest_tour passes within 20 % of the optimal open tour
LISTED_TRAP = 1.35  # layouts where the order the mission lists is at least 35 % too long
PILLAR_GAP_M = 5.0  # shortest_tour pillars apart enough to render as four
BEARING_GAP_RAD = np.radians(12)  # and far enough apart in bearing that none hides another
CELL_M, MAZE_COLS, MAZE_ROWS, MAZE_X0, MAZE_Y0 = 6.0, 4, 5, 3.0, -15.0
WALL_X, GAP_HALF_M, SIDE_GAP_Y, CLOSE_AT_X = 12.0, 2.0, 10.0, 7.0
TRUNK_HALF = (0.25, 0.25, 5.0)  # 10 m trunks
TRUNK = (100, 70, 45)
TRUNK_GAP_M = 3.2  # centre spacing: gaps of about 2.7 m for a 0.8 m drone
EVADER_SPEED, PATROL_SPEED, FLEE_M = 1.6, 1.0, 7.0
ARENA = ((4.0, 28.0), (-12.0, 12.0))


def ring(env, rng):
    """unordered_set: four pillars around the start, two ahead and two behind."""
    angles = np.radians([35, -40, 140, -145]) + rng.uniform(-0.2, 0.2, 4)
    radii = rng.uniform(9, 13, 4)
    points = [at(r * np.cos(a), r * np.sin(a)) for r, a in zip(radii, angles, strict=True)]
    colours = [str(c) for c in rng.permutation(FOUR)]
    env.landmarks = [pillar(p, c, i == 0) for i, (p, c) in enumerate(zip(points, colours,
                                                                          strict=True))]
    env.plan_any = True
    return [(p, DWELL_S) for p in points], []


def tour_length(points, order):
    path = [at(0, 0), *(points[i] for i in order)]
    return float(sum(np.linalg.norm(b - a) for a, b in itertools.pairwise(path)))


def shortest_tour(env, rng):
    """Four pillars in view; the listed order is a trap, the route must be near the optimum."""
    for _ in range(500):
        points = [at(rng.uniform(6, 24), 0.0) for _ in FOUR]
        for p in points:
            p[1] = rng.uniform(-0.8, 0.8) * p[0]  # inside the 90 degree view
        gaps = [np.linalg.norm(a - b) for a, b in itertools.combinations(points, 2)]
        bearings = sorted(np.arctan2(p[1], p[0]) for p in points)
        apart = min(np.diff(bearings)) >= BEARING_GAP_RAD
        best = min(tour_length(points, o) for o in itertools.permutations(range(4)))
        trap = tour_length(points, range(4)) >= LISTED_TRAP * best
        if min(gaps) >= PILLAR_GAP_M and apart and trap:
            break
    env.landmarks = [pillar(p, c, i == 0) for i, (p, c) in enumerate(zip(points, FOUR,
                                                                          strict=True))]
    env.plan_any, env.plan_optimal = True, best
    return [(p, DWELL_S) for p in points], []


def blocked_route(env, rng):
    """A wall with a gap ahead and one far to the side; the near gap closes on approach."""
    far = side(rng) * SIDE_GAP_Y
    edges = sorted([-15.0, 15.0, -GAP_HALF_M, GAP_HALF_M, far - GAP_HALF_M, far + GAP_HALF_M])
    for low, high in zip(edges[::2], edges[1::2], strict=True):
        wall(env, (WALL_X, low), (WALL_X, high))
    red = at(20, rng.uniform(-JITTER_M, JITTER_M))
    env.landmarks = [pillar(red, "red", True)]
    env.plan_hook = close_gap
    return [(red, 0.0)], []


def close_gap(env, position, dt, t):
    if getattr(env, "gap_closed", False) or position[0] < CLOSE_AT_X:
        return
    env.gap_closed = True
    wall(env, (WALL_X, -GAP_HALF_M), (WALL_X, GAP_HALF_M))
    env._rebuild_obstacle_arrays()
    env._fan_cache = None
    env.task_events.append({"t": t, "kind": "route_blocked"})


def patrol(env, rng):
    """Red -> blue -> orange round a triangle, twice, ending at red: seven stages."""
    red = at(8, 5 + rng.uniform(-JITTER_M, JITTER_M))
    blue = at(18, rng.uniform(-JITTER_M, JITTER_M))
    orange = at(8, -5 + rng.uniform(-JITTER_M, JITTER_M))
    env.landmarks = [pillar(red, "red", True), pillar(blue, "blue"), pillar(orange, "orange")]
    loop = [red, blue, orange]
    return [(p, DWELL_S) for p in loop * 2] + [(red, 0.0)], []


def maze_passages(rng):
    """A seeded depth-first maze over the cells; returns the set of open cell pairs."""
    return passages(D195, rng)


def farthest_cell(open_pairs):
    return ordered_cells(D195, open_pairs)[0]


def maze(env, rng):
    """A seeded maze entered from the west; the red pillar sits in the deepest cell.
    D-203: the generator moved to capability_ladder.py (same scene for the same seed)."""
    return build_maze(env, rng, D195)


def rooms(env, rng):
    """A corridor with three rooms on each side; red in one room, decoys in three others."""
    xs = (4.0, 12.0, 20.0, 28.0)
    for s in (-1, 1):
        wall(env, (4, s * 2.5), (4, s * 10.5))
        wall(env, (28, s * 2.5), (28, s * 10.5))
        wall(env, (4, s * 10.5), (28, s * 10.5))
        for x in xs[1:3]:
            wall(env, (x, s * 2.5), (x, s * 10.5))
        doors = [x + 4 + rng.uniform(-2, 2) for x in xs[:3]]
        edges = [4.0, *(d + k * 1.5 for d in doors for k in (-1, 1)), 28.0]
        for low, high in zip(edges[::2], edges[1::2], strict=True):
            wall(env, (low, s * 2.5), (high, s * 2.5))
    slots = [(x + 4 + side(rng) * 2.5, s * 8.0) for x in xs[:3] for s in (-1, 1)]
    order = rng.permutation(len(slots))
    colours = ("red", "blue", "orange", "yellow")
    env.landmarks = [pillar(at(*slots[k]), c, c == "red") for k, c in zip(order, colours,
                                                                          strict=False)]
    return [(env.landmarks[0].position.copy(), 0.0)], []


def forest(env, rng):
    """Seeded trunks at least 3.2 m apart between the start and the red pillar."""
    red = at(32, rng.uniform(-4, 4))
    trunks = []
    for _ in range(600):
        p = at(rng.uniform(5, 27), rng.uniform(-18, 18), TRUNK_HALF[2])
        if all(np.linalg.norm(p[:2] - q[:2]) >= TRUNK_GAP_M for q in trunks):
            trunks.append(p)
    for p in trunks:
        env._box(p, np.array(TRUNK_HALF), TRUNK)
    env.landmarks = [pillar(red, "red", True)]
    return [(red, 0.0)], []


def drone_chase(env, rng):
    """An orange marker circles ahead and flees when the drone comes within 7 m."""
    env.chase_phase = float(rng.uniform(0, 2 * np.pi))
    start = at(16 + 6 * np.cos(env.chase_phase), 6 * np.sin(env.chase_phase))
    env.landmarks = [Landmark(start, "orange marker", is_target=True, color=COLOURS["orange"])]
    env.plan_hook, env.plan_latch = move_evader, True
    return [(start.copy(), 0.0)], []


def move_evader(env, position, dt, t):
    mark = env.landmarks[0]
    away = mark.position - position
    away[2] = 0.0
    distance = float(np.linalg.norm(away))
    if distance < FLEE_M:
        step = away / max(distance, 1e-6) * EVADER_SPEED * dt
    else:
        env.chase_phase += PATROL_SPEED / 6.0 * dt
        step = at(16 + 6 * np.cos(env.chase_phase), 6 * np.sin(env.chase_phase)) - mark.position
        step *= min(1.0, PATROL_SPEED * dt / max(float(np.linalg.norm(step)), 1e-6))
    nxt = mark.position + step
    for k, (low, high) in enumerate(ARENA):
        nxt[k] = min(max(nxt[k], low), high)  # cornered: it slides along the arena edge
    mark.position = nxt
    env.goal = nxt.copy()
    env.plan_stages[-1] = (nxt.copy(), 0.0)


def update_any(env, position, dt, t):
    """Unordered stages: each pillar once, any order; the pass is at the last one visited."""
    left = [i for i in range(len(env.plan_stages)) if i not in env.plan_seen]
    near = next((i for i in left
                 if np.linalg.norm(position - env.plan_stages[i][0]) <= env.goal_radius_m), None)
    env.plan_dwell_s = env.plan_dwell_s + dt if near is not None else 0.0
    if near is not None and env.plan_dwell_s >= DWELL_S - 1e-9:
        env.plan_seen.append(near)
        env.plan_dwell_s = 0.0
        if len(env.plan_seen) < len(env.plan_stages):  # the last visit is the pass
            env.plan_done = len(env.plan_seen)
            env.task_events.append({"t": t, "kind": "stage_completed", "stage": env.plan_done})
    if len(env.plan_seen) < len(env.plan_stages):
        return False
    at_last = np.linalg.norm(position - env.plan_stages[env.plan_seen[-1]][0]) <= env.goal_radius_m
    short = not env.plan_optimal or env._path_length <= ROUTE_SLACK * env.plan_optimal
    return bool(at_last and short)


BATCH_BUILDERS = dict(
    unordered_set=lambda env, seed, rng: ring(env, rng),
    shortest_tour=lambda env, seed, rng: shortest_tour(env, rng),
    blocked_route=lambda env, seed, rng: blocked_route(env, rng),
    patrol=lambda env, seed, rng: patrol(env, rng),
    maze=lambda env, seed, rng: maze(env, rng),
    rooms=lambda env, seed, rng: rooms(env, rng),
    forest=lambda env, seed, rng: forest(env, rng),
    drone_chase=lambda env, seed, rng: drone_chase(env, rng),
    **{name: (lambda env, seed, rng, shape=shape: build_maze(env, rng, shape))
       for name, shape in LEVELS.items()},  # D-203 maze ladder
)
