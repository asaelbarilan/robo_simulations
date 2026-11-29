"""D-203 maze ladder: one task family made harder step by step, to find where each
architecture stops passing, where only one is left, and where none is.

Level 2 is the D-195 maze itself (same scene for the same seed). The levels raise one thing
each, so a level that one architecture passes and the next fails names the ability it lacks:
  maze_l1  3 x 3 cells of 6 m            short corridors, few turns (exploration, easy)
  maze     4 x 5 cells of 6 m            the D-195 maze (level 2)
  maze_l3  6 x 7 cells of 5 m            longer, more dead ends (exploration, memory)
  maze_l4  8 x 9 cells of 4 m            narrower, many dead ends (exploration under clutter)
  maze_l5  maze_l4 + loops + an orange   cycles defeat a "never go back" explorer, and the
           decoy pillar in a dead end    red/orange confusion of the VLM (D-191) returns
Rows are odd so the entrance (the middle west cell) is centred on the start; every level fits
inside the 45 m geofence. Scoring is the maze's: stop within 2 m of the red pillar, which sits
in the deepest cell. Nothing here reaches normal observations.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from uavsim.adapters.gym.capability_layouts import at, pillar, wall


@dataclass(frozen=True)
class Shape:
    cols: int
    rows: int
    cell_m: float
    loops: float = 0.0  # fraction of cells that get one extra opening (cycles)
    decoy: bool = False  # an orange pillar in the deepest other dead end
    x0: float = 3.0

    @property
    def y0(self):
        return -self.rows * self.cell_m / 2


D195 = Shape(4, 5, 6.0)  # the D-195 maze: y0 = -15, as before
LEVELS = dict(maze_l1=Shape(3, 3, 6.0), maze_l3=Shape(6, 7, 5.0), maze_l4=Shape(8, 9, 4.0),
              maze_l5=Shape(8, 9, 4.0, loops=0.15, decoy=True))
DECOY_APART_CELLS = 2  # the decoy is more than two cells (grid steps) from the red pillar
LADDER = ("maze_l1", "maze", "maze_l3", "maze_l4", "maze_l5")


def start_cell(shape):
    return (0, shape.rows // 2)


def neighbours(shape, cell):
    i, j = cell
    return [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= i + a < shape.cols and 0 <= j + b < shape.rows]


def passages(shape, rng):
    """A seeded depth-first maze over the cells; returns the set of open cell pairs."""
    start = start_cell(shape)
    seen, stack, open_pairs = {start}, [start], set()
    while stack:
        nbrs = [n for n in neighbours(shape, stack[-1]) if n not in seen]
        if not nbrs:
            stack.pop()
            continue
        nxt = nbrs[int(rng.integers(len(nbrs)))]
        open_pairs.add(frozenset([stack[-1], nxt]))
        seen.add(nxt)
        stack.append(nxt)
    return open_pairs


def add_loops(shape, open_pairs, rng):
    """Open extra interior walls so the maze has cycles (level 5)."""
    closed = sorted({frozenset([c, n]) for c in itertools.product(range(shape.cols),
                                                                  range(shape.rows))
                     for n in neighbours(shape, c)} - open_pairs, key=sorted)
    count = round(shape.loops * shape.cols * shape.rows)
    for k in rng.choice(len(closed), size=min(count, len(closed)), replace=False):
        open_pairs.add(closed[int(k)])


def depths(shape, open_pairs):
    """Breadth-first corridor distance, in cells, from the entrance cell."""
    start = start_cell(shape)
    depth, frontier = {start: 0}, [start]
    while frontier:
        cell = frontier.pop(0)
        for other in neighbours(shape, cell):
            if frozenset([cell, other]) in open_pairs and other not in depth:
                depth[other] = depth[cell] + 1
                frontier.append(other)
    return depth


def ordered_cells(shape, open_pairs):
    """Cells deepest first (ties broken by the larger cell index, as D-195 did)."""
    depth = depths(shape, open_pairs)
    return sorted(depth, key=lambda c: (depth[c], c), reverse=True)


def build_walls(env, shape, open_pairs):
    s = shape.cell_m
    for i, j in itertools.product(range(shape.cols), range(shape.rows)):
        x, y = shape.x0 + s * i, shape.y0 + s * j
        if frozenset([(i, j), (i + 1, j)]) not in open_pairs:
            wall(env, (x + s, y), (x + s, y + s))  # east side
        if frozenset([(i, j), (i, j + 1)]) not in open_pairs:
            wall(env, (x, y + s), (x + s, y + s))  # north side
        if j == 0:
            wall(env, (x, y), (x + s, y))
        if i == 0 and j != shape.rows // 2:
            wall(env, (x, y), (x, y + s))  # the entrance is the middle west cell


def centre(shape, cell):
    return at(shape.x0 + shape.cell_m * (cell[0] + 0.5), shape.y0 + shape.cell_m * (cell[1] + 0.5))


def dead_end(shape, open_pairs, cell):
    return sum(frozenset([cell, n]) in open_pairs for n in neighbours(shape, cell)) == 1


def build_maze(env, rng, shape=D195):
    """A seeded maze entered from the west; the red pillar sits in the deepest cell."""
    open_pairs = passages(shape, rng)
    if shape.loops:
        add_loops(shape, open_pairs, rng)
    build_walls(env, shape, open_pairs)
    cells = ordered_cells(shape, open_pairs)
    red = centre(shape, cells[0])
    env.landmarks = [pillar(red, "red", True)]
    if shape.decoy:
        apart = [c for c in cells[1:] if abs(c[0] - cells[0][0]) + abs(c[1] - cells[0][1])
                 > DECOY_APART_CELLS]
        other = next((c for c in apart if dead_end(shape, open_pairs, c)), cells[1])
        env.landmarks.append(pillar(centre(shape, other), "orange"))
    return [(red, 0.0)], []
