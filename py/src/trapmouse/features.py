"""Phase 1: board-analysis features shared by heuristics and planners.

All functions take the blocked bitmask `b` and the mouse cell `m`. The mouse
cell itself counts as free. "Escape" means reaching any free edge cell.

  escape_layers      BFS layers outward from the mouse (bitmasks)
  escape_distance    d = fewest mouse moves to reach an edge (INF if enclosed)
  shortest_paths     number of shortest escape routes and, for every cell on at
                     least one of them, how many shortest routes pass through it
  reachable_region   bitmask of free cells the mouse can reach
  min_cut            max number of vertex-disjoint escape routes = fewest
                     blockers needed to enclose the mouse (Menger's theorem),
                     plus the cells used by one maximum set of routes
  candidate_actions  the cells worth considering for the next blocker
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

from trapmouse.trap_env import INF, TrapTheMouse


def escape_layers(env: TrapTheMouse, b: int, m: int) -> Tuple[List[int], int]:
    """Return (layers, visited). layers[k] = free cells at BFS distance k from m.

    Stops at the first layer that contains an edge cell, so if the mouse can
    escape, len(layers)-1 == escape distance. If it cannot, `visited` is the
    whole reachable region.
    """
    free = env.FULL & ~b
    frontier = 1 << m
    visited = frontier
    layers = [frontier]
    if frontier & env.EDGE:
        return layers, visited
    while True:
        frontier = env.expand(frontier) & free & ~visited
        if not frontier:
            return layers, visited
        visited |= frontier
        layers.append(frontier)
        if frontier & env.EDGE:
            return layers, visited


def escape_distance(env: TrapTheMouse, b: int, m: int) -> float:
    layers, _ = escape_layers(env, b, m)
    return len(layers) - 1 if layers[-1] & env.EDGE else INF


def reachable_region(env: TrapTheMouse, b: int, m: int) -> int:
    free = env.FULL & ~b
    frontier = visited = 1 << m
    while frontier:
        frontier = env.expand(frontier) & free & ~visited
        visited |= frontier
    return visited


class PathInfo(NamedTuple):
    d: float                 # escape distance (INF if enclosed)
    n_paths: int             # number of shortest escape routes (0 if enclosed)
    through: Dict[int, int]  # cell -> number of shortest routes through it (excludes mouse)
    region: int              # reachable region bitmask (only complete when enclosed)
    layer: Dict[int, int] = {}  # route cell -> its distance from the mouse


def shortest_paths(env: TrapTheMouse, b: int, m: int) -> PathInfo:
    layers, visited = escape_layers(env, b, m)
    if not layers[-1] & env.EDGE:
        return PathInfo(INF, 0, {}, visited)
    d = len(layers) - 1
    if d == 0:
        return PathInfo(0, 1, {}, visited)
    nb = env.neighbors
    # forward counts: number of shortest paths from m to each cell
    cm = {m: 1}
    layer_cells = [[m]]
    for k in range(1, d + 1):
        cells = env.bits(layers[k] & env.EDGE) if k == d else env.bits(layers[k])
        prev = layers[k - 1]
        for v in cells:
            cm[v] = sum(cm[u] for u in nb[v] if (prev >> u) & 1)
        layer_cells.append(cells)
    # backward counts: number of shortest continuations from each cell to an edge
    ce = {v: 1 for v in layer_cells[d]}
    for k in range(d - 1, -1, -1):
        nxt = layer_cells[k + 1]
        nxt_mask = sum(1 << v for v in nxt)
        for v in layer_cells[k]:
            ce[v] = sum(ce[w] for w in nb[v] if (nxt_mask >> w) & 1)
    through, layer = {}, {}
    for k in range(1, d + 1):
        for v in layer_cells[k]:
            t = cm[v] * ce[v]
            if t:
                through[v] = t
                layer[v] = k
    return PathInfo(d, ce[m], through, visited, layer)


def min_cut(env: TrapTheMouse, b: int, m: int) -> Tuple[int, set]:
    """Max number of vertex-disjoint mouse->edge paths (= min vertex cut).

    Unit vertex capacities via the standard in/out vertex split, solved by
    BFS augmenting paths (Edmonds-Karp). The value is at most 6. Returns
    (cut_value, cells_on_flow_paths). Blocking a cell that carries no flow can
    never reduce the cut, so the returned cells are the only candidates that can.
    """
    free = env.FULL & ~b
    if (env.EDGE >> m) & 1:
        return 0, set()
    nb = env.neighbors
    is_edge = env.is_edge
    # Node encoding: in(v) = 2v, out(v) = 2v+1, sink = -1. Source = out(m).
    src = 2 * m + 1
    used = set()          # v with flow on in(v)->out(v)
    succ: Dict[int, int] = {}   # out(u)->in(w) flow: u -> w   (u != m)
    msucc = set()         # w with flow out(m)->in(w)
    pred: Dict[int, int] = {}   # w -> u where out(u)->in(w) carries flow
    sunk = set()          # edge cells t with flow out(t)->sink
    flow = 0
    while True:
        parent = {src: None}
        q = deque([src])
        found = False
        while q and not found:
            x = q.popleft()
            v, side = x >> 1, x & 1
            if side == 1:  # out(v)
                if is_edge[v]:
                    if v not in sunk:
                        parent[-1] = x
                        found = True
                        break
                else:
                    for w in nb[v]:
                        if w != m and (free >> w) & 1:
                            y = 2 * w
                            if y in parent:
                                continue
                            flowed = (w in msucc) if v == m else (succ.get(v) == w)
                            if not flowed:
                                parent[y] = x
                                q.append(y)
                if v != m and v in used:   # reverse of in(v)->out(v)
                    y = 2 * v
                    if y not in parent:
                        parent[y] = x
                        q.append(y)
            else:  # in(v)
                if v not in used:
                    y = 2 * v + 1
                    if y not in parent:
                        parent[y] = x
                        q.append(y)
                u = pred.get(v)           # reverse of out(u)->in(v)
                if u is not None:
                    y = 2 * u + 1
                    if y not in parent:
                        parent[y] = x
                        q.append(y)
        if not found:
            break
        flow += 1
        # augment along parent pointers
        y = -1
        x = parent[y]
        while x is not None:
            if y == -1:
                sunk.add(x >> 1)
            else:
                xv, xs, yv, ys = x >> 1, x & 1, y >> 1, y & 1
                if xs == 0 and ys == 1 and xv == yv:          # in->out forward
                    used.add(xv)
                elif xs == 1 and ys == 0 and xv == yv:        # out->in reverse (cancel)
                    used.discard(xv)
                elif xs == 1 and ys == 0:                     # out(xv)->in(yv) forward
                    if xv == m:
                        msucc.add(yv)
                    else:
                        succ[xv] = yv
                    pred[yv] = xv
                else:                                         # in(xv)->out(yv): cancel out(yv)->in(xv)
                    if yv == m:
                        msucc.discard(xv)
                    else:
                        succ.pop(yv, None)
                    pred.pop(xv, None)
            y = x
            x = parent[x]
    return flow, used


def candidate_actions(env: TrapTheMouse, b: int, m: int, k: int = None,
                      info: PathInfo = None, flow_cells=None) -> List[int]:
    """Cells worth blocking, most promising first.

    Cells on shortest escape routes (ranked by how many routes use them), then
    cells on a maximum set of disjoint routes, then the mouse's free neighbors.
    Blocking any other cell cannot change the escape distance, the number of
    shortest routes, or the min cut. If the mouse is enclosed, returns its free
    neighbors (any block inside the region keeps the win).
    """
    info = info or shortest_paths(env, b, m)
    ranked = sorted(info.through, key=lambda v: -info.through[v])
    seen = set(ranked)
    if flow_cells:
        for v in sorted(flow_cells):
            if v not in seen:
                ranked.append(v)
                seen.add(v)
    for v in env.free_neighbors(b, m):
        if v not in seen:
            ranked.append(v)
            seen.add(v)
    if k is not None:
        # keep the mouse's neighbors even when truncating
        top = ranked[:k]
        top += [v for v in env.free_neighbors(b, m) if v not in top]
        return top
    return ranked


# ---------------------------------------------------------------------------
# Fitted leaf evaluation (weights produced by fit_value.py).

# The model the planners use unless told otherwise.
DEFAULT_VALUE_MODEL = str(Path(__file__).resolve().parents[2] / "models" / "value_v2.json")

FEATURE_NAMES = ["d", "1/d", "log_paths", "free_nbrs", "greedy_nbrs", "exits_d",
                 "log_exits_d1", "log_exits_d2", "log_region", "cut", "d_minus_cut"]


def position_features(env: TrapTheMouse, b: int, m: int, use_cut: bool = True):
    """Raw features of a position with the player to move, or None if the mouse
    is enclosed (a certain win) or already on an edge.

      d             escape distance
      log_paths     log(number of shortest escape routes)
      free_nbrs     free cells next to the mouse
      greedy_nbrs   neighbors that start a shortest route (the greedy set G)
      exits_d       free edge cells at distance exactly d
      log_exits_d1  log(1 + free edge cells within distance d+1); _d2: within d+2
      log_region    log(number of non-edge cells the mouse can reach)
      cut           blocks needed to enclose the mouse (0 if use_cut is False)
    """
    info = shortest_paths(env, b, m)
    if info.d == INF or info.d == 0:
        return None
    d = int(info.d)
    free = env.FULL & ~b
    inner = ~env.EDGE
    frontier = visited = 1 << m
    exits = []                      # exits[k] = free edge cells at distance k
    while frontier:
        exits.append((frontier & env.EDGE).bit_count())
        frontier = env.expand(frontier & inner) & free & ~visited
        visited |= frontier
    within = lambda k: sum(exits[:k + 1])
    cut = min_cut(env, b, m)[0] if use_cut else 0
    return [
        float(d), 1.0 / d, math.log(info.n_paths),
        float((env.nbr_mask[m] & free).bit_count()),
        float(sum(1 for k in info.layer.values() if k == 1)),
        float(exits[d]), math.log1p(within(d + 1)), math.log1p(within(d + 2)),
        math.log((visited & inner).bit_count()),
        float(cut), float(d - cut) if use_cut else 0.0,
    ]


def model_inputs(f, eps: float):
    """Regression inputs: bias, features, then ε and √ε, each alone and times every
    feature. √ε is there because win rates rise steeply as ε leaves 0."""
    s = math.sqrt(eps)
    return [1.0] + f + [eps] + [eps * x for x in f] + [s] + [s * x for x in f]


class FittedValue:
    """Logistic model of the player's win probability, returned as a value in [-1, 1]."""

    def __init__(self, path: str = None):
        import json
        with open(path or DEFAULT_VALUE_MODEL) as fh:
            spec = json.load(fh)
        self.w = spec["weights"]
        self.use_cut = spec["use_cut"]
        self.turn_w = spec.get("turn_weights")   # None for models fitted without it

    def __call__(self, env: TrapTheMouse, b: int, m: int) -> float:
        if (env.EDGE >> m) & 1:
            return -1.0
        f = position_features(env, b, m, self.use_cut)
        if f is None:
            return 1.0
        z = sum(w * x for w, x in zip(self.w, model_inputs(f, env.epsilon)))
        return math.tanh(z / 2.0)      # = 2·sigmoid(z) − 1

    def win_and_turns(self, env: TrapTheMouse, b: int, m: int):
        """(win probability, expected further blocks until the mouse is trapped,
        given that the player wins). For a position that is not enclosed."""
        f = position_features(env, b, m, self.use_cut)
        x = model_inputs(f, env.epsilon)
        p = 1.0 / (1.0 + math.exp(-sum(w * v for w, v in zip(self.w, x))))
        turns = max(1.0, sum(w * v for w, v in zip(self.turn_w, x)))
        return p, turns
