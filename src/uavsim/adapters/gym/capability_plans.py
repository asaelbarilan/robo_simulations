"""D-188 harder planning tasks for CapabilityEnv: scenes and private, staged scoring.

The 12 original tasks saturate (basic and obstacle tasks pass almost everywhere) and only two
planning tasks discriminate. These add the designs the benchmarks use
(docs/research/EVALUATION_20261024.md): a length gradient (ordered visits of 3 and 4 objects,
LoTa-Bench / LH-VLN), a condition with a search, a revisit from memory, and a spatial
relation. Each task is a sequence of stages with per-stage credit (LH-VLN style), and some
have forbidden objects whose visit is the wrong branch. Positions vary with the seed, so seeds
are different scenes. Nothing here reaches normal observations: scoring is evaluator-only.

D-194 (docs/research/PLANNING_BENCHMARKS_20261028.md) makes them harder for the planner
combinations that saturate D-193: a six-stage tour with returns (length + memory, LH-VLN), a
colour chain whose second target is read from a cue at the first (dependent step), a pillar
moved mid-mission (replan after a broken plan, LoTa-Bench), and two walls of coloured gates
named by riddles (CognitiveDroneBench's reasoning gates, ported to this renderer).

D-195 adds the first batch of the task catalogue (capability_batch.py); this module keeps the
scoring: unordered stages, per-scene hooks (a gap that closes, a fleeing marker) and a latch.
"""

from __future__ import annotations

import numpy as np

from uavsim.adapters.gym.capability_batch import BATCH_BUILDERS, BATCH_SCENARIOS, update_any
from uavsim.adapters.gym.capability_layouts import COLOURS, DWELL_S, JITTER_M, at, pillar, side
from uavsim.adapters.gym.capability_maze_cues import CUE_BUILDERS, CUE_SCENARIOS

PLAN_SCENARIOS = ("ordered_visit_3", "ordered_visit_4", "conditional_search", "revisit",
                  "spatial_relation", "tour_6", "colour_chain", "moved_pillar", "reasoning_gates",
                  *BATCH_SCENARIOS, *CUE_SCENARIOS)
SEED_SALT = 7919
WALLS_X = (8.0, 18.0)  # reasoning_gates: two walls, each with three gates
GATES_Y = (-7.0, 0.0, 7.0)
GATE_HALF_M = 2.0  # 4 m openings
WALL_HALF_Y = 15.0
GATE_COLOURS = ("blue", "yellow", "orange")
ASKED_GATES = ("yellow", "blue")  # wall 1: a ripe banana; wall 2: a clear sky
GATE = -1.0  # a stage scored by crossing its gate, not by dwelling near a point


def ordered(env, colours, rng):
    """Pillars ahead in alternating lanes, visited in the stated order; the last one is the stop."""
    points = [at(8 + 6 * i, (4 if i % 2 == 0 else -4) + rng.uniform(-JITTER_M, JITTER_M))
              for i in range(len(colours))]
    env.landmarks = [pillar(p, c, i == len(points) - 1)
                     for i, (p, c) in enumerate(zip(points, colours, strict=True))]
    return [(p, DWELL_S) for p in points[:-1]] + [(points[-1], 0.0)], []


def conditional_search(env, seed, rng):
    """Blue straight ahead on even seeds, absent on odd ones; red always behind (search)."""
    red = at(-8, 6 * side(rng))
    env.landmarks = [pillar(red, "red", seed % 2 == 1)]
    if seed % 2 == 0:
        blue = at(12, rng.uniform(-JITTER_M, JITTER_M))
        env.landmarks.append(pillar(blue, "blue", True))
        return [(blue, 0.0)], [red]  # going to red when blue is in view is the wrong branch
    return [(red, 0.0)], []


def revisit(env, rng):
    """Red, then blue, then back to red, which is out of view from the blue pillar."""
    red = at(8, 3 + rng.uniform(-JITTER_M, JITTER_M))
    blue = at(16, -3 + rng.uniform(-JITTER_M, JITTER_M))
    env.landmarks = [pillar(red, "red", True), pillar(blue, "blue")]
    return [(red, DWELL_S), (blue, DWELL_S), (red, 0.0)], []


def spatial_relation(env, rng):
    """Two red pillars; the target is the one next to the car, which side depends on the seed."""
    flip = side(rng)
    car_y = flip * 4.0
    env._car(12, car_y, False)
    beside = at(12, car_y + flip * 2.8)
    alone = at(12, -car_y)
    env.landmarks = [pillar(beside, "red", True), pillar(alone, "red")]
    return [(beside, 0.0)], [alone]


def tour_6(env, rng):
    """Four pillars in order, then back to blue and to red: six stages, two from memory."""
    stages, _ = ordered(env, ("red", "blue", "orange", "yellow"), rng)
    red, blue = stages[0][0], stages[1][0]
    env.landmarks[-1].is_target = False
    env.landmarks[0].is_target = True
    return [(p, DWELL_S) for p, _ in stages] + [(blue, DWELL_S), (red, 0.0)], []


def colour_chain(env, rng):
    """A cube next to the red pillar names the next pillar by its colour (blue or yellow)."""
    lane = side(rng)
    red = at(8, 4 * lane + rng.uniform(-JITTER_M, JITTER_M))
    cue = "blue" if rng.integers(2) else "yellow"
    env._box(at(red[0], red[1] + 2.5 * lane, 0.5), at(0.5, 0.5, 0.5), COLOURS[cue])
    ys = (5.0, -5.0) if rng.integers(2) else (-5.0, 5.0)
    blue, yellow = at(16, ys[0]), at(16, ys[1])
    chosen, other = (blue, yellow) if cue == "blue" else (yellow, blue)
    env.landmarks = [pillar(red, "red"), pillar(blue, "blue", cue == "blue"),
                     pillar(yellow, "yellow", cue == "yellow")]
    return [(red, DWELL_S), (chosen, 0.0)], [other]


def moved_pillar(env, rng):
    """Ordered visit of three; once red is done the blue pillar moves out of view, behind."""
    stages, forbidden = ordered(env, ("red", "blue", "orange"), rng)
    env.plan_move = (1, at(2, -9 * side(rng)))
    return stages, forbidden


def gate_wall(env, x, colours):
    """A wall with three 4 m gates; coloured posts and a lintel frame each gate."""
    edges = sorted([-WALL_HALF_Y, WALL_HALF_Y]
                   + [y + s * GATE_HALF_M for y in GATES_Y for s in (-1, 1)])
    for low, high in zip(edges[::2], edges[1::2], strict=True):
        env._box(at(x, (low + high) / 2, 4), at(0.6, (high - low) / 2, 4))
    for y, colour in zip(GATES_Y, colours, strict=True):
        rgb = COLOURS[colour]
        for s in (-1, 1):
            env._box(at(x, y + s * (GATE_HALF_M + 0.2), 3), at(0.7, 0.2, 3), rgb)
        env._box(at(x, y, 6.5), at(0.7, GATE_HALF_M + 0.4, 0.5), rgb)


def reasoning_gates(env, rng):
    """Two walls of blue / yellow / orange gates (seeded order), then the red pillar."""
    stages = []
    for x, asked in zip(WALLS_X, ASKED_GATES, strict=True):
        colours = tuple(str(c) for c in rng.permutation(GATE_COLOURS))
        gate_wall(env, x, colours)
        stages.append((at(x, GATES_Y[colours.index(asked)]), GATE))
    red = at(26, rng.uniform(-JITTER_M, JITTER_M))
    env.landmarks = [pillar(red, "red", True)]
    return [*stages, (red, 0.0)], []


BUILDERS = dict(
    ordered_visit_3=lambda env, seed, rng: ordered(env, ("red", "blue", "orange"), rng),
    ordered_visit_4=lambda env, seed, rng: ordered(env, ("red", "blue", "orange", "yellow"), rng),
    conditional_search=conditional_search,
    revisit=lambda env, seed, rng: revisit(env, rng),
    spatial_relation=lambda env, seed, rng: spatial_relation(env, rng),
    tour_6=lambda env, seed, rng: tour_6(env, rng),
    colour_chain=lambda env, seed, rng: colour_chain(env, rng),
    moved_pillar=lambda env, seed, rng: moved_pillar(env, rng),
    reasoning_gates=lambda env, seed, rng: reasoning_gates(env, rng),
    **BATCH_BUILDERS,
    **CUE_BUILDERS,  # D-211 maze tasks with a language cue
)


def build_plan_scene(env, seed):
    """Sets landmarks / obstacles, env.goal and the staged plan for a D-188 / D-194 scenario."""
    rng = np.random.default_rng(seed + SEED_SALT)
    env.plan_move, env.plan_hook, env.plan_optimal = None, None, 0.0
    env.plan_any = env.plan_latch = env.plan_caught = env.gap_closed = False
    env.plan_seen = []
    stages, forbidden = BUILDERS[env.scenario](env, seed, rng)
    env.goal = stages[-1][0].copy()
    env.target_label = next(m.label for m in env.landmarks if m.is_target)
    env.plan_stages, env.plan_forbidden = stages, forbidden
    env.plan_done, env.plan_dwell_s, env.plan_wrong = 0, 0.0, False


def move_pillar(env, t):
    """moved_pillar: after the first stage, the next pillar and its stage point move."""
    if env.plan_move is None or env.plan_done != 1:
        return
    index, target = env.plan_move
    env.landmarks[index].position = target.copy()
    env.plan_stages[index] = (target.copy(), env.plan_stages[index][1])
    env.plan_move = None
    env.task_events.append({"t": t, "kind": "pillar_moved", "stage": index + 1})


def cross_gates(env, previous, position, t):
    """Score a forward crossing of a gate wall: through the asked gate, or the wrong branch."""
    if env.plan_done >= len(env.plan_stages) - 1:
        return
    point, kind = env.plan_stages[env.plan_done]
    if kind != GATE or not previous[0] < point[0] <= position[0]:
        return
    fraction = (point[0] - previous[0]) / (position[0] - previous[0])
    y = previous[1] + fraction * (position[1] - previous[1])
    correct = bool(abs(y - point[1]) <= GATE_HALF_M)
    env.plan_wrong |= not correct
    env.plan_done += correct
    env.task_events.append({"t": t, "kind": "gate_crossed", "correct": correct})
    if correct:
        env.task_events.append({"t": t, "kind": "stage_completed", "stage": env.plan_done})


def update_plan(env, previous, position, dt, t):
    """Advance the staged plan; True when every stage is done and the drone is at the last one."""
    if env.plan_hook is not None:
        env.plan_hook(env, position, dt, t)
    if env.plan_any:
        return update_any(env, position, dt, t)
    cross_gates(env, previous, position, t)
    radius = env.goal_radius_m
    env.plan_wrong |= any(np.linalg.norm(position - f) <= radius for f in env.plan_forbidden)
    last = len(env.plan_stages) - 1
    while env.plan_done < last:
        point, dwell = env.plan_stages[env.plan_done]
        if dwell == GATE:
            break  # scored by cross_gates
        near = np.linalg.norm(position - point) <= radius
        env.plan_dwell_s = env.plan_dwell_s + dt if near else 0.0
        if env.plan_dwell_s < dwell - 1e-9:
            break
        env.plan_done += 1
        env.plan_dwell_s = 0.0
        env.task_events.append({"t": t, "kind": "stage_completed", "stage": env.plan_done})
        move_pillar(env, t)
    final = env.plan_done == last and np.linalg.norm(position - env.plan_stages[-1][0]) <= radius
    env.plan_caught |= bool(env.plan_latch and final)  # drone_chase: a catch stays a catch
    return bool((final or env.plan_caught) and not env.plan_wrong)


def plan_extras(env):
    """Per-stage credit for the status (the final stage counts once it is complete)."""
    total = len(getattr(env, "plan_stages", ()))
    done = getattr(env, "plan_done", 0) + (1 if env._task_complete and total else 0)
    optimal = getattr(env, "plan_optimal", 0.0)
    return dict(stages_done=float(min(done, total)), stages_total=float(total),
                wrong_object=float(getattr(env, "plan_wrong", False)),
                route_ratio=env._path_length / optimal if optimal else 0.0)
