"""Exact solution of the MDP on small boards by memoized dynamic programming.

Blockers are never removed, so the state graph is acyclic and the optimal value
satisfies

    V*(B, m) = +1                                   if the mouse is enclosed
    V*(B, m) = max_a  Σ_{m'} π(m' | B ∪ {a}, m) · ( -1 if m' is an edge cell
                                                     else V*(B ∪ {a}, m') )

with a trapped mouse (no free neighbor after the block) worth +1. An enclosed
mouse is a certain win: every later block shrinks its region until it is trapped.
The win probability under optimal play is (V* + 1) / 2.

State reduction. Only the free cells the mouse can still reach affect the game,
so states are stored as (region, m) with every other cell treated as blocked.
Only blocks inside the region are searched. That leaves out "wasted" blocks on
unreachable cells; test_exact.py checks against a solver without this reduction
that leaving them out never changes the value on 5×5 boards.

    python -m trapmouse.exact --size 5 --eps 0 0.25 1 --boards 200
"""

from __future__ import annotations

import argparse
import random
import sys
import time

from trapmouse.features import reachable_region
from trapmouse.policies import Policy
from trapmouse.trap_env import State, TrapTheMouse

sys.setrecursionlimit(10_000)


class ExactSolver:
    """Optimal values and actions for one board size and one mouse ε."""

    def __init__(self, env: TrapTheMouse, reduce: bool = True, max_states: int = None):
        self.env = env
        self.reduce = reduce          # False = plain (B, m) states and every legal action
        self.max_states = max_states  # raise MemoryError past this many stored states
        self.V = {}

    # ------------------------------------------------------------- internals
    def _key(self, b: int, m: int) -> int:
        """Canonical blocked mask: everything the mouse cannot reach counts as blocked."""
        if not self.reduce:
            return b
        return self.env.FULL & ~reachable_region(self.env, b, m)

    def _actions(self, b: int, m: int):
        """Free cells to try, cells next to the mouse first (better bounds sooner)."""
        env = self.env
        free = env.FULL & ~b & ~(1 << m)
        near = free & env.nbr_mask[m]
        return env.bits(near) + env.bits(free & ~near)

    def _escape_bound(self, b: int, m: int) -> float:
        """Sound upper bound on V*(b, m) from the mouse's very next move.

        Let E be the free edge cells next to the mouse and F all its free
        neighbors. One block removes at most one cell of E. If |E| >= 2 the best
        the player can do is block one of them, after which the mouse still steps
        onto an edge with probability (1-ε) + ε(|E|-1)/(|F|-1). Every other
        outcome is worth at most +1.
        """
        env = self.env
        near = env.nbr_mask[m] & ~b
        e = (near & env.EDGE).bit_count()
        if e < 2:
            return 1.0
        f = near.bit_count()
        eps = env.epsilon
        return 1.0 - 2.0 * ((1.0 - eps) + eps * (e - 1) / (f - 1))

    def _outcomes(self, b: int, m: int, a: int):
        """(upper bound on the value of blocking a, outcomes).

        outcomes is None if the block traps the mouse, else a list of
        (probability, next blocked mask, next mouse cell, upper bound on that
        outcome's value) with the most damaging outcomes first.
        """
        env = self.env
        b2 = b | (1 << a)
        dist = env.mouse_distribution(b2, m)
        if not dist:
            return 1.0, None
        out, upper = [], 0.0
        for m2, p in dist.items():
            u = -1.0 if env.is_edge[m2] else self._escape_bound(b2, m2)
            upper += p * u
            out.append((p, b2, m2, u))
        out.sort(key=lambda t: t[3])
        return upper, out

    def _q(self, outcomes, upper: float, alpha: float = -2.0) -> float:
        """Exact value of an action given its outcomes; may stop early with an
        upper bound <= alpha. `upper` is the bound returned by _outcomes."""
        if outcomes is None:
            return 1.0
        env = self.env
        bound = upper   # replace each outcome's bound by its exact value as we go
        for p, b2, m2, u in outcomes:
            if u > -1.0:
                bound += p * (self._value(self._key(b2, m2), m2) - u)
                if bound <= alpha:
                    return bound
        return bound

    def _value(self, b: int, m: int) -> float:
        """V* for a canonical state (b already passed through _key)."""
        key = (b, m)
        v = self.V.get(key)
        if v is not None:
            return v
        env = self.env
        if not (reachable_region(env, b, m) & env.EDGE):
            v = 1.0
        else:
            cap = self._escape_bound(b, m)
            v = -1.0
            if cap > -1.0:
                cands = [(a,) + self._outcomes(b, m, a) for a in self._actions(b, m)]
                cands.sort(key=lambda t: -t[1])       # most promising bound first
                for a, upper, outcomes in cands:
                    if upper <= v:                     # no remaining action can do better
                        break
                    q = self._q(outcomes, upper, v)
                    if q > v:
                        v = q
                        if v >= cap - 1e-12:
                            break
        if self.max_states is not None and len(self.V) >= self.max_states:
            raise MemoryError(f"more than {self.max_states} states")
        self.V[key] = v
        return v

    # ------------------------------------------------------------- public API
    def value(self, state: State) -> float:
        """Optimal expected reward in [-1, 1] with the player to move."""
        b, m = state
        if self.env.is_edge[m]:
            return -1.0
        return self._value(self._key(b, m), m)

    def win_probability(self, state: State) -> float:
        return (self.value(state) + 1.0) / 2.0

    def q_values(self, state: State) -> dict:
        """Exact value of every block inside the mouse's reachable region."""
        b, m = state
        b = self._key(b, m)
        out = {}
        for a in self._actions(b, m):
            upper, outcomes = self._outcomes(b, m, a)
            out[a] = self._q(outcomes, upper)
        return out

    def best_actions(self, state: State, tol: float = 1e-9) -> list:
        q = self.q_values(state)
        if not q:
            return []
        best = max(q.values())
        return [a for a, v in q.items() if v >= best - tol]


class DiscountedSolver(ExactSolver):
    """Optimal play for the objective E[gamma^T · 1(win)], T = blocks until the
    mouse is trapped. Values are in [0, 1].

        U(B, m) = max_a  gamma · ( 1 if the block traps the mouse, else
                                   Σ_{m'} π(m' | B ∪ {a}, m) · (0 if m' is an edge else U(B ∪ {a}, m')) )

    Enclosure is no longer the end: the solver also plays out the trapping, so
    it finds the fastest finish as well.
    """

    def __init__(self, env: TrapTheMouse, gamma: float, max_states: int = None):
        super().__init__(env, reduce=True, max_states=max_states)
        self.gamma = gamma

    def _cap(self, b: int, m: int) -> float:
        """Upper bound on U(b, m): one block, then survive the mouse's next move."""
        return self.gamma * (self._escape_bound(b, m) + 1.0) / 2.0

    def _outcomes(self, b: int, m: int, a: int):
        env, g = self.env, self.gamma
        b2 = b | (1 << a)
        dist = env.mouse_distribution(b2, m)
        if not dist:
            return g, None
        out, upper = [], 0.0
        for m2, p in dist.items():
            u = 0.0 if env.is_edge[m2] else self._cap(b2, m2)
            upper += p * u
            out.append((p, b2, m2, u))
        out.sort(key=lambda t: t[3])
        return g * upper, out

    def _q(self, outcomes, upper: float, alpha: float = -1.0) -> float:
        if outcomes is None:
            return self.gamma
        bound = upper
        for p, b2, m2, u in outcomes:
            if u > 0.0:
                bound += self.gamma * p * (self._value(self._key(b2, m2), m2) - u)
                if bound <= alpha:
                    return bound
        return bound

    def _value(self, b: int, m: int) -> float:
        key = (b, m)
        v = self.V.get(key)
        if v is not None:
            return v
        v, cap = 0.0, self._cap(b, m)
        if cap > 0.0:
            cands = [(a,) + self._outcomes(b, m, a) for a in self._actions(b, m)]
            cands.sort(key=lambda t: -t[1])
            for a, upper, outcomes in cands:
                if upper <= v:
                    break
                q = self._q(outcomes, upper, v)
                if q > v:
                    v = q
                    if v >= cap - 1e-12:
                        break
        if self.max_states is not None and len(self.V) >= self.max_states:
            raise MemoryError(f"more than {self.max_states} states")
        self.V[key] = v
        return v

    def value(self, state: State) -> float:
        """Optimal E[gamma^T · 1(win)] with the player to move."""
        b, m = state
        if self.env.is_edge[m]:
            return 0.0
        return self._value(self._key(b, m), m)

    def win_probability(self, state: State) -> float:
        raise NotImplementedError("use ExactSolver for the undiscounted win probability")


class ExactPolicy(Policy):
    """Plays an optimal block. Only practical on small boards (see module docstring).

    With gamma < 1 it plays optimally for E[gamma^T · 1(win)] instead, which
    prefers faster wins.
    """

    solvers = {}   # (size, ε, gamma) -> solver, shared by all instances in the process

    def __init__(self, gamma=1.0, seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        self.gamma = float(gamma)

    def __call__(self, env, state):
        env = self.model(env)
        key = (env.size, env.epsilon, self.gamma)
        solver = self.solvers.get(key)
        if solver is None:
            solver = ExactSolver(env) if self.gamma >= 1.0 else DiscountedSolver(env, self.gamma)
            self.solvers[key] = solver
        best = solver.best_actions(state)
        if not best:   # region is just the mouse's cell; cannot happen in a live game
            return self.rng.choice(env.legal_actions(state))
        return self.rng.choice(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=5)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--boards", type=int, default=200)
    ap.add_argument("--blocks", type=str, default="2-4", help="starting blocks, e.g. 3 or 2-4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    blocks = tuple(int(x) for x in args.blocks.split("-")) if "-" in args.blocks else int(args.blocks)

    print(f"{args.size}x{args.size} board, {args.blocks} starting blocks, {args.boards} boards")
    print(f"{'eps':>6}{'optimal win prob':>18}{'states':>12}{'seconds':>10}")
    for eps in args.eps:
        env = TrapTheMouse(size=args.size, epsilon=eps, n_initial_blocks=blocks)
        solver = ExactSolver(env)
        t0 = time.perf_counter()
        total = 0.0
        for i in range(args.boards):
            total += solver.win_probability(env.reset(rng=random.Random(args.seed * 1_000_003 + i)))
        print(f"{eps:>6.2f}{total / args.boards:>18.4f}{len(solver.V):>12}{time.perf_counter() - t0:>10.1f}",
              flush=True)


if __name__ == "__main__":
    main()
