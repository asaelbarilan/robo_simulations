"""D-211 maze tasks with a language cue, so WHERE to explore can be reasoned about.

In a cue-free maze the nearest frontier is close to optimal (L3MVN: an LLM's frontier choice
gains only through cues; docs/research/AGENT_ARCHITECTURE_20261103.md), so a maze alone cannot
show planning. These three give the mission text something true to reason with. Each uses the
maze_l3 shape and the same seeded layout as maze_l3 (same seed, same walls):
  maze_region  the part of the maze the red pillar is in ("in the north-east part")
  maze_route   the corridor route from the entrance cell, in cells ("east 2 cells, ...")
  maze_order   a blue pillar in another dead end, to be visited first
The drone starts at the entrance facing east (+x); directions are compass words, as in A1's
opening menu (react.py). The text is built from the seed before the flight (mission_text); scoring stays the
evaluator's. Nothing here reaches normal observations.
"""

from __future__ import annotations

import itertools

import numpy as np

from uavsim.adapters.gym.capability_ladder import (
    LEVELS,
    build_walls,
    centre,
    dead_end,
    neighbours,
    ordered_cells,
    passages,
    start_cell,
)
from uavsim.adapters.gym.capability_layouts import DWELL_S, pillar

SHAPE = LEVELS["maze_l3"]
CUE_SCENARIOS = ("maze_region", "maze_route", "maze_order")
CUE_SALT = 7919  # = capability_plans.SEED_SALT: build_plan_scene's rng (tested)
APART_CELLS = 2  # the blue pillar is more than two cells (grid steps) from the red one
MOVES = {(1, 0): "east", (-1, 0): "west", (0, 1): "north", (0, -1): "south"}
TAIL = ("find the red pillar and stop within 2 metres of it. Stay below 7 metres and do not "
        "touch the walls.")


def layout(seed):
    return passages(SHAPE, np.random.default_rng(seed + CUE_SALT))


def corridor(open_pairs, goal):
    """Cells of the corridor route from the entrance cell to `goal`."""
    start = start_cell(SHAPE)
    parent, frontier = {start: None}, [start]
    while frontier:
        cell = frontier.pop(0)
        for other in neighbours(SHAPE, cell):
            if frozenset([cell, other]) in open_pairs and other not in parent:
                parent[other] = cell
                frontier.append(other)
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def route_words(path):
    """'east 2 cells, north 1 cell, ...' from consecutive cells (run-length)."""
    runs = []
    for a, b in itertools.pairwise(path):
        word = MOVES[(b[0] - a[0], b[1] - a[1])]
        if runs and runs[-1][0] == word:
            runs[-1][1] += 1
        else:
            runs.append([word, 1])
    return ", ".join(f"{w} {n} cell{'s' if n > 1 else ''}" for w, n in runs)


def region_words(cell):
    north_south = ("south" if cell[1] < SHAPE.rows // 2 else
                   "north" if cell[1] > SHAPE.rows // 2 else "")
    east_west = "west" if cell[0] < SHAPE.cols / 2 else "east"
    return "-".join(w for w in (north_south, east_west) if w)


def blue_cell(open_pairs, cells):
    red = cells[0]
    apart = [c for c in cells[1:] if abs(c[0] - red[0]) + abs(c[1] - red[1]) > APART_CELLS]
    return next((c for c in apart if dead_end(SHAPE, open_pairs, c)), cells[1])


def mission_text(name, seed):
    open_pairs = layout(seed)
    cells = ordered_cells(SHAPE, open_pairs)
    if name == "maze_region":
        return (f"The red pillar is in the {region_words(cells[0])} part of the maze ahead "
                f"(you start facing east, so north is to your left). Enter the maze, {TAIL}")
    if name == "maze_route":
        return ("Enter the maze through the opening ahead. From the entrance cell the corridor "
                f"route to the red pillar is: {route_words(corridor(open_pairs, cells[0]))} "
                f"(each cell is {SHAPE.cell_m:.0f} metres; you start facing east). "
                f"Follow it, {TAIL}")
    return ("A blue pillar and a red pillar are inside the maze ahead. First find the blue "
            "pillar and stay within 2 metres of it for at least half a second, then "
            + TAIL)


def build_cue_maze(env, name, rng):
    """The maze_l3 walls and red pillar; maze_order also places the blue pillar first."""
    open_pairs = passages(SHAPE, rng)
    build_walls(env, SHAPE, open_pairs)
    cells = ordered_cells(SHAPE, open_pairs)
    red = centre(SHAPE, cells[0])
    env.landmarks = [pillar(red, "red", True)]
    if name != "maze_order":
        return [(red, 0.0)], []
    blue = centre(SHAPE, blue_cell(open_pairs, cells))
    env.landmarks.append(pillar(blue, "blue"))
    return [(blue, DWELL_S), (red, 0.0)], []


CUE_BUILDERS = {name: (lambda env, seed, rng, name=name: build_cue_maze(env, name, rng))
                for name in CUE_SCENARIOS}
