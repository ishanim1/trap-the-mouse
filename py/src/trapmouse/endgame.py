"""Finishing quickly once the mouse is enclosed.

An enclosed mouse cannot reach an edge, so the game is won; what is left is to
trap it (no free neighbor) in as few blocks as possible. Inside an enclosed
region every neighbor is equally far from an edge, so the mouse moves uniformly
at random whatever ε is.

  turns_to_trap   exact minimum expected number of blocks, by dynamic programming
                  over (region, mouse) states; practical for small regions
  finish_action   the exact best block for small regions, otherwise the block
                  that leaves the mouse the smallest region
  FastFinish      wraps any policy: the policy plays until the mouse is
                  enclosed, then finish_action takes over
"""

from __future__ import annotations

from trapmouse.features import reachable_region
from trapmouse.policies import Policy

EXACT_LIMIT = 10     # largest region (in cells, including the mouse's) solved exactly


class EndgameSolver:
    def __init__(self, env):
        self.env = env
        self.T = {}      # (region, mouse) -> minimum expected blocks to trap

    def _after(self, region: int, m: int, a: int):
        """Expected further blocks after blocking a (0 if that traps the mouse)."""
        env = self.env
        left = region & ~(1 << a)
        moves = env.bits(env.nbr_mask[m] & left)
        if not moves:
            return 0.0
        blocked = env.FULL & ~left
        return sum(self.turns(reachable_region(env, blocked, m2), m2) for m2 in moves) / len(moves)

    def turns(self, region: int, m: int) -> float:
        """Minimum expected blocks to trap a mouse at m whose reachable cells are `region`."""
        key = (region, m)
        t = self.T.get(key)
        if t is None:
            cells = self.env.bits(region & ~(1 << m))
            t = 1.0 + min((self._after(region, m, a) for a in cells), default=0.0)
            self.T[key] = t
        return t

    def best_actions(self, region: int, m: int, tol: float = 1e-9):
        cells = self.env.bits(region & ~(1 << m))
        cost = {a: self._after(region, m, a) for a in cells}
        best = min(cost.values())
        return [a for a in cells if cost[a] <= best + tol]


_solvers = {}


def solver_for(env) -> EndgameSolver:
    s = _solvers.get(env.size)
    if s is None:
        s = _solvers[env.size] = EndgameSolver(env)
    return s


def turns_to_trap(env, b: int, m: int) -> float:
    """Exact minimum expected blocks to trap an enclosed mouse (small regions only)."""
    return solver_for(env).turns(reachable_region(env, b, m), m)


def estimate_turns(region_cells: int) -> float:
    """Rough expected blocks to trap an enclosed mouse from the size of its region.

    Fitted to about 18,000 enclosed positions from games finished by
    finish_action: mean blocks were 1.0 for regions of 1-2 cells, 2.8 for 8-10,
    5.3 for 15-19 and 9.1 for 50 or more.
    """
    if region_cells <= 2:
        return 1.0
    if region_cells <= EXACT_LIMIT:
        return 0.5 + 0.75 * region_cells ** 0.5
    return 0.63 + 1.10 * region_cells ** 0.5


def finish_action(env, b: int, m: int, rng):
    """A block for an enclosed mouse: exact for small regions, greedy otherwise."""
    region = reachable_region(env, b, m)
    if region.bit_count() <= EXACT_LIMIT:
        return rng.choice(solver_for(env).best_actions(region, m))
    # Large region: cut off as much as possible, then crowd the mouse.
    best, best_key = [], None
    for a in env.bits(region & ~(1 << m)):
        b2 = b | (1 << a)
        key = (reachable_region(env, b2, m).bit_count(), (env.nbr_mask[m] & ~b2).bit_count())
        if best_key is None or key < best_key:
            best, best_key = [a], key
        elif key == best_key:
            best.append(a)
    return rng.choice(best)


class FastFinish(Policy):
    """Play `base` until the mouse is enclosed, then trap it as fast as possible."""

    def __init__(self, base: Policy):
        super().__init__()
        self.base = base
        self.rng = base.rng

    def reset(self):
        if hasattr(self.base, "reset"):
            self.base.reset()

    def __call__(self, env, state):
        b, m = state
        if not (reachable_region(env, b, m) & env.EDGE):
            return finish_action(env, b, m, self.rng)
        return self.base(env, state)
