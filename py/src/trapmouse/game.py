"""Game setup and hints shared by the desktop GUI (scripts/play.py) and the
browser version (web/).

  START_BLOCKS     how many blockers a new game starts with, by board size
  optimal_blocks   the best block(s) for a position: exact where the position
                   is small enough to solve, otherwise the best planner's choice
"""

from __future__ import annotations

from pathlib import Path

from trapmouse.endgame import EXACT_LIMIT, solver_for
from trapmouse.exact import ExactSolver
from trapmouse.features import reachable_region
from trapmouse.policies import make_policy
from trapmouse.trap_env import TrapTheMouse

# Each new game starts with a random number of blockers in this range (inclusive).
START_BLOCKS = {5: (4, 7), 7: (5, 9), 11: (8, 14)}

# The exact solver is only practical on 5x5 boards, or on a larger board once
# the mouse has few cells left to reach.
EXACT_MAX_SIZE = 5
EXACT_MAX_REGION = 16
EXACT_MAX_STATES = 500_000

FITTED_MODEL = Path(__file__).resolve().parents[2] / "models" / "value_v2.json"


def optimal_blocks(env: TrapTheMouse, state, solvers: dict):
    """Best block(s) for `state` against the mouse model in `env`.

    Returns (cells, kind, win probability or None). kind is
      "exact"    every block that maximizes the win probability (exact solver)
      "finish"   mouse enclosed: every block that traps it in the fewest
                 expected turns (exact)
      "approx"   position too large to solve: the best planner's choice
    `solvers` caches exact solvers by (board size, epsilon).
    """
    b, m = state
    region = reachable_region(env, b, m)
    cells = env.bits(region & ~(1 << m))
    if not cells:
        return [], "exact", None
    if not (region & env.EDGE):                       # enclosed: the game is won
        if region.bit_count() <= EXACT_LIMIT:
            return solver_for(env).best_actions(region, m), "finish", 1.0
        # Large region: cut off as much as possible, then crowd the mouse.
        def key(a):
            b2 = b | (1 << a)
            return (reachable_region(env, b2, m).bit_count(), (env.nbr_mask[m] & ~b2).bit_count())
        best = min(map(key, cells))
        return [a for a in cells if key(a) == best], "approx", 1.0
    if env.size <= EXACT_MAX_SIZE or region.bit_count() <= EXACT_MAX_REGION:
        skey = (env.size, env.epsilon)
        solver = solvers.get(skey)
        if solver is None:
            solver = solvers[skey] = ExactSolver(env, max_states=EXACT_MAX_STATES)
        try:
            return solver.best_actions(state), "exact", solver.win_probability(state)
        except MemoryError:
            del solvers[skey]                         # too big after all
    action = make_policy(f"mcts:value={FITTED_MODEL}")(env, state)
    return [action], "approx", None
