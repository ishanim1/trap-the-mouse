"""Player policies. Each is a callable policy(env, state) -> action.

Phase 0 baselines:   random, block_greedy
Phase 2 heuristics:  max_distance, min_paths, block_ahead, min_region, min_cut
Human rules:         rules (an ordered list of simple checks, see RulePolicy)
Planners (search.py, exact.py) are registered here too, so every
policy can be built from a spec string such as "expectimax:depth=2,k=8".
"""

from __future__ import annotations

import importlib
import random

from trapmouse.features import (candidate_actions, min_cut, reachable_region,
                      shortest_paths)
from trapmouse.trap_env import INF, TrapTheMouse


class Policy:
    """Base class: seeded tie-breaking and optional planning model override."""

    def __init__(self, seed=None, model_eps=None):
        self.rng = random.Random(seed)
        self.model_eps = model_eps  # if set, plan as if the mouse had this ε

    def model(self, env: TrapTheMouse) -> TrapTheMouse:
        return env if self.model_eps is None else env.with_epsilon(self.model_eps)

    def argmax(self, items, key):
        """Highest key, ties broken uniformly at random."""
        best, best_k = [], None
        for it in items:
            k = key(it)
            if best_k is None or k > best_k:
                best, best_k = [it], k
            elif k == best_k:
                best.append(it)
        return self.rng.choice(best)


# ----------------------------------------------------------------- Phase 0
class RandomPolicy(Policy):
    """Block a uniformly random free cell."""

    def __call__(self, env, state):
        return self.rng.choice(env.legal_actions(state))


class BlockGreedyMovePolicy(Policy):
    """Block the neighbor the greedy mouse most wants to move to next."""

    def __call__(self, env, state):
        b, m = state
        F = env.free_neighbors(b, m)
        dist = env.distances_to_edge(b)
        best = min(dist[n] for n in F)
        return self.rng.choice([n for n in F if dist[n] == best])


# ----------------------------------------------------------------- Phase 2
class OneStepPolicy(Policy):
    """Try each candidate blocker and keep the one whose resulting board scores best.

    Scores are computed right after the block, before the mouse moves.
    """

    def candidates(self, env, b, m):
        return candidate_actions(env, b, m)

    def score(self, env, b, m):
        raise NotImplementedError

    def __call__(self, env, state):
        b, m = state
        return self.argmax(self.candidates(env, b, m), key=lambda a: self.score(env, b | 1 << a, m))


class MaxDistancePolicy(OneStepPolicy):
    """Maximize the mouse's escape distance; break ties with fewer shortest routes."""

    def score(self, env, b, m):
        info = shortest_paths(env, b, m)
        return (info.d, -info.n_paths)


class MinPathsPolicy(OneStepPolicy):
    """Minimize the number of shortest escape routes; break ties with larger distance."""

    def score(self, env, b, m):
        info = shortest_paths(env, b, m)
        if info.d == INF:
            return (1, 0, 0)
        return (0, -info.n_paths, info.d)


class BlockAheadPolicy(Policy):
    """Block the busiest cell k steps ahead on the mouse's shortest escape routes.

    "Busiest" = carries the most shortest routes. k is clipped to the escape
    distance, so near the edge this blocks the escape cell itself. k=1 is a
    smarter version of block_greedy.
    """

    def __init__(self, k=2, seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        self.k = int(k)

    def __call__(self, env, state):
        b, m = state
        info = shortest_paths(env, b, m)
        if info.d == INF:
            return self.rng.choice(env.free_neighbors(b, m))
        target = min(self.k, int(info.d))
        cells = [v for v in info.through if info.layer[v] == target]
        return self.argmax(cells, key=lambda v: info.through[v])


class MinRegionPolicy(OneStepPolicy):
    """Minimize the free area the mouse can reach; break ties by escape distance."""

    def candidates(self, env, b, m):
        region = reachable_region(env, b, m) & ~(1 << m)
        return env.bits(region)

    def score(self, env, b, m):
        region = reachable_region(env, b, m)
        enclosed = not (region & env.EDGE)
        info_d = INF if enclosed else shortest_paths(env, b, m).d
        return (enclosed, -bin(region).count("1"), info_d)


class MinCutPolicy(OneStepPolicy):
    """Minimize the number of blockers still needed to enclose the mouse.

    Ties broken by larger escape distance, then fewer shortest routes.
    """

    def candidates(self, env, b, m):
        _, cells = min_cut(env, b, m)
        return candidate_actions(env, b, m, flow_cells=cells)

    def score(self, env, b, m):
        info = shortest_paths(env, b, m)
        if info.d == INF:
            return (1, 0, 0, 0)
        cut, _ = min_cut(env, b, m)
        return (0, -cut, info.d, -info.n_paths)


# ----------------------------------------------------------------- human rules
class RulePolicy(Policy):
    """An ordered list of simple rules a person can check by eye.

    Every cell on a shortest escape route or next to the mouse is a candidate.
    Candidates are compared on the first rule; ties go to the second, and so on;
    remaining ties are broken at random. `order` names the rules, separated by
    "+", for example "rules:order=trap+nofork+dist+paths".

      trap     the block leaves the mouse with no way to any edge
      nofork   after the block, no cell the mouse would step to next has two or
               more open edge cells beside it (from such a cell one block cannot
               stop it)
      forks    fewer such cells among the mouse's next steps (graded nofork)
      dist     the mouse's escape distance after the block is larger
      paths    fewer shortest escape routes after the block
      firsts   fewer different first steps that start a shortest route
      busy     more of the current shortest routes pass through the cell
      exit     the cell is an edge cell
      wall     more of the cell's six sides are already blocked or off the board
      far      the cell is farther from the mouse;  near: closer
    """

    def __init__(self, order="trap+nofork+dist+paths", seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        self.order = [r for r in str(order).split("+") if r]
        unknown = [r for r in self.order if not hasattr(self, "rule_" + r)]
        if unknown:
            raise ValueError(f"unknown rules: {unknown}")
        self._hex = {}

    def hex_distance(self, env, u, v):
        """Steps between two cells on an empty board."""
        key = (env.size, u)
        dist = self._hex.get(key)
        if dist is None:
            dist, frontier, seen, k = {}, 1 << u, 1 << u, 0
            while frontier:
                for c in env.bits(frontier):
                    dist[c] = k
                frontier = env.expand(frontier) & ~seen
                seen |= frontier
                k += 1
            self._hex[key] = dist
        return dist[v]

    # each rule returns a number; larger is better
    def rule_trap(self, c):
        return c["after"].d == INF

    def _fork_count(self, c):
        env, b2 = c["env"], c["b2"]
        free = env.FULL & ~b2
        return sum(1 for v, k in c["after"].layer.items()
                   if k == 1 and (env.is_edge[v] or (env.nbr_mask[v] & env.EDGE & free).bit_count() >= 2))

    def rule_nofork(self, c):
        return self._fork_count(c) == 0

    def rule_forks(self, c):
        return -self._fork_count(c)

    def rule_dist(self, c):
        return c["after"].d

    def rule_paths(self, c):
        return -c["after"].n_paths

    def rule_firsts(self, c):
        return -sum(1 for k in c["after"].layer.values() if k == 1)

    def rule_busy(self, c):
        return c["before"].through.get(c["a"], 0)

    def rule_exit(self, c):
        return c["env"].is_edge[c["a"]]

    def rule_wall(self, c):
        env, a = c["env"], c["a"]
        return (env.nbr_mask[a] & c["b"]).bit_count() + 6 - len(env.neighbors[a])

    def rule_far(self, c):
        return self.hex_distance(c["env"], c["m"], c["a"])

    def rule_near(self, c):
        return -self.hex_distance(c["env"], c["m"], c["a"])

    def scores(self, env, b, m):
        """{candidate cell: tuple of rule values}."""
        before = shortest_paths(env, b, m)
        out = {}
        for a in candidate_actions(env, b, m, info=before):
            b2 = b | 1 << a
            c = dict(env=env, b=b, m=m, a=a, b2=b2, before=before, after=shortest_paths(env, b2, m))
            out[a] = tuple(getattr(self, "rule_" + r)(c) for r in self.order)
        return out

    def __call__(self, env, state):
        s = self.scores(env, *state)
        return self.argmax(s, key=s.get)


# ----------------------------------------------------------------- registry
def _lazy(module, cls):
    def make(**kw):
        mod = importlib.import_module(f"trapmouse.{module}")
        return getattr(mod, cls)(**kw)
    return make


POLICIES = {
    "random": RandomPolicy,
    "block_greedy": BlockGreedyMovePolicy,
    "max_distance": MaxDistancePolicy,
    "min_paths": MinPathsPolicy,
    "block_ahead": BlockAheadPolicy,
    "min_region": MinRegionPolicy,
    "min_cut": MinCutPolicy,
    "rules": RulePolicy,
    "expectimax": _lazy("search", "ExpectimaxPolicy"),
    "rollout": _lazy("search", "RolloutPolicy"),
    "mcts": _lazy("search", "MCTSPolicy"),
    "exact": _lazy("exact", "ExactPolicy"),
}


def _parse(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(v.lower(), v)


def make_policy(spec: str, seed=None):
    """'name' or 'name:key=val,key=val' -> policy instance.

    A leading "fast+" (for example "fast+mcts:iters=300") wraps the policy so
    that once the mouse is enclosed it is trapped as quickly as possible.
    """
    if spec.startswith("fast+"):
        from trapmouse.endgame import FastFinish
        return FastFinish(make_policy(spec[len("fast+"):], seed=seed))
    name, _, args = spec.partition(":")
    kw = {}
    for part in filter(None, args.split(",")):
        k, _, v = part.partition("=")
        kw[k.strip()] = _parse(v.strip())
    return POLICIES[name](seed=seed, **kw)
