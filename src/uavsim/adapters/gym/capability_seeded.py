"""B7 (D-206): seeded layouts for the twelve capability tasks.

D-204: CapabilityEnv.reset overwrote the seeded scene, so nine tasks had one fixed layout and
three flipped by seed parity; held-out seeds were repeated runs, not new scenes. With
layout="seeded" each task draws its geometry from the seed, keeping what the task tests
(the target in view or behind, the gate rule, the passage closing in reaction range, the
obstacles on the path but off the line of sight). Only the evaluator and the renderer see it;
known_goal's coordinate is in its mission text, as before. layout="fixed" (the default) keeps
the original scenes bit for bit. The harder tasks (capability_plans) were already seeded.
"""

from __future__ import annotations

import math

import numpy as np

from uavsim.adapters.gym.capability_layouts import side

SEED_SALT = 104729
KNOWN_GOAL_TEXT = "Fly to world ENU coordinate ({:g}, {:g}, {:g}) metres and stop within 2 metres."
VIEW_SLOPE = 0.35  # |y| <= 0.35 x: about 19 degrees, inside the 45 degree half view
FOLLOW_TURN_RAD = math.radians(20)
DRAWS = 50  # obstacle scenes redraw until the pillar is in view


def layout_rng(seed):
    return np.random.default_rng(seed * SEED_SALT + 17)


def point(x, y=0.0, z=3.0):
    return np.array([x, y, z], dtype=float)


def known_goal_position(seed):
    """Whole metres, so the mission text states the goal exactly."""
    rng = layout_rng(seed)
    return point(rng.integers(9, 16), rng.integers(-5, 6), rng.integers(2, 5))


def known_goal_text(seed):
    return KNOWN_GOAL_TEXT.format(*known_goal_position(seed))


def ahead_in_view(rng):
    x = rng.uniform(9, 15)
    return point(x, rng.uniform(-VIEW_SLOPE, VIEW_SLOPE) * x)


def turn_search(env, rng):
    env.target_side = side(rng)
    env.goal = point(rng.uniform(-10, -6), env.target_side * rng.uniform(5, 10))


def overturned_vehicle(env, rng):
    env.target_side = side(rng)
    x, spread = rng.uniform(10, 14), rng.uniform(3.5, 5.5)
    for flip in (-1, 1):
        env._car(x, flip * spread, flip == env.target_side)
    env.goal = point(x, env.target_side * spread, 3.2)


def conditional_gate(env, rng):
    """The same wall and openings (centres y = +-5), moved along x; the blocked side is drawn."""
    env.left_blocked = bool(env.params.get("left_blocked", rng.integers(2) == 1))
    env.gate_x = rng.uniform(7, 10)
    for y, half_y in [(-12, 4), (0, 2), (12, 4)]:
        env._box(point(env.gate_x, y, 4), point(0.6, half_y, 4))
    if env.left_blocked:
        env._box(point(env.gate_x, 5, 4), point(0.6, 3, 4))
    env.goal = point(env.gate_x + rng.uniform(6, 10), rng.uniform(-4, 4))


def ordered_visit(env, rng):
    first = point(rng.uniform(6, 10), side(rng) * rng.uniform(2.5, 5))
    env.goal = point(rng.uniform(14, 18), side(rng) * rng.uniform(2.5, 5))
    env.subgoals = [first]


def closing_passage(env, rng):
    """The wall moves along x between 13 and 16 m: at 2 m/s and a 3 s closure the drone is
    still at least 7 m away, the reaction room of the fixed scene."""
    env.passage_x = rng.uniform(13, 16)
    for flip in (-1, 1):
        env._box(point(env.passage_x, flip * 8, 4), point(0.6, 3, 4))
    env.goal = point(env.passage_x + rng.uniform(8, 12), rng.uniform(-3, 3))


def follow_target(env, rng):
    env.follow_start = point(rng.uniform(7, 9), rng.uniform(-1.5, 1.5))
    angle = rng.uniform(-FOLLOW_TURN_RAD, FOLLOW_TURN_RAD)
    env.follow_dir = np.array([math.cos(angle), math.sin(angle), 0.0])
    env.goal = env.follow_start.copy()


def along(goal, fraction, offset):
    """A point at `fraction` of the start-goal line, `offset` metres to its left."""
    normal = np.array([-goal[1], goal[0], 0.0]) / np.linalg.norm(goal[:2])
    return goal * fraction + normal * offset


def obstacle_boxes(scenario, goal, rng):
    """D-156 probes: posts 0.7 m off the straight line (blocking the drone, not the view)."""
    flip = side(rng)
    if scenario == "obstacle_post":
        return [(along(goal, rng.uniform(0.4, 0.6), flip * 0.7), (0.3, 0.3, 2.5))]
    if scenario == "obstacle_slalom":
        return [(along(goal, rng.uniform(0.33, 0.42), -flip * 0.7), (0.3, 0.3, 2.5)),
                (along(goal, rng.uniform(0.66, 0.75), flip * 0.7), (0.3, 0.3, 2.5))]
    middle = along(goal, rng.uniform(0.4, 0.6), 0.0)
    return [(point(middle[0], middle[1], 1.65), (0.3, 4, 1.65))]  # top 3.3 m: a control


def obstacle_scene(env, rng):
    """Redraw until the pillar is in view by the environment's own visibility test (the one the
    fixed scenes pass; over the low wall only the pillar's upper part shows, as in D-156)."""
    for _ in range(DRAWS):
        env.goal = point(rng.uniform(10, 14), rng.uniform(-2, 2))
        env.obstacles = []
        for centre, half in obstacle_boxes(env.scenario, env.goal, rng):
            env._box(point(centre[0], centre[1], half[2]), np.array(half, dtype=float))
        env._rebuild_obstacle_arrays()
        if env._visible_goal():
            return
    raise RuntimeError(f"no pillar in view in {DRAWS} draws for {env.scenario}")


def plain_target(env, rng):
    env.goal = ahead_in_view(rng)


BUILDERS = dict(visible_target=plain_target, approach_hover=plain_target,
                turn_search=turn_search, overturned_vehicle=overturned_vehicle,
                conditional_gate=conditional_gate, ordered_visit=ordered_visit,
                closing_passage=closing_passage, follow_target=follow_target,
                obstacle_post=obstacle_scene, obstacle_slalom=obstacle_scene,
                obstacle_low_wall=obstacle_scene)


def build_seeded_scene(env, seed):
    """Draw the scene of one of the twelve tasks from the seed (env.reset with layout=seeded)."""
    if env.scenario == "known_goal":
        env.goal = known_goal_position(seed)
        return
    BUILDERS[env.scenario](env, layout_rng(seed))
