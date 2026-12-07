"""
A Trap the Mouse environment modeled as an MDP.

Matches the formulation in the project proposal:

  State       s = (B, m)    B = set of blocked cells (stored as an int bitmask),
                            m = cell index of the mouse.
  Action      a = a free cell (not blocked, not the mouse) to block.
  Transition  B' = B U {a}. Let F = N(m) \\ B' be the mouse's free neighbors and
              G ⊆ F the "greedy" neighbors with minimum BFS distance to a free
              edge cell. The mouse moves to m' with probability
                  π(m' | B', m) = (1-ε)·1[m'∈G]/|G| + ε/|F|.
  Terminal    F = ∅          -> player wins, reward +1
              m' is an edge  -> mouse wins,  reward -1
              otherwise reward 0.

Board layout is "odd-r" offset coordinates: an 11x11 grid of pointy-top hexes
in which odd rows are shifted half a cell to the right. Cell index = r*size + c.

If the mouse is enclosed (no free path to any edge) but not yet trapped, every
neighbor has infinite distance, so G = F and the mouse moves uniformly.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union

INF = float("inf")


class State(NamedTuple):
    blocked: int  # bitmask over cell indices
    mouse: int    # cell index


class Transition(NamedTuple):
    prob: float
    next_state: State
    reward: float
    done: bool


class TrapTheMouse:
    def __init__(
        self,
        size: int = 11,
        epsilon: float = 0.0,
        n_initial_blocks: Union[int, Tuple[int, int]] = (6, 10),
        seed: Optional[int] = None,
    ):
        if size < 3 or size % 2 == 0:
            raise ValueError("size must be an odd integer >= 3")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.size = size
        self.n_cells = size * size
        self.epsilon = epsilon
        self.n_initial_blocks = n_initial_blocks
        self.rng = random.Random(seed)
        self.center = (size // 2) * size + size // 2

        self.neighbors: List[Tuple[int, ...]] = [
            tuple(self._compute_neighbors(i)) for i in range(self.n_cells)
        ]
        self.is_edge: List[bool] = [
            self._rc(i)[0] in (0, size - 1) or self._rc(i)[1] in (0, size - 1)
            for i in range(self.n_cells)
        ]
        self.edge_cells: Tuple[int, ...] = tuple(i for i in range(self.n_cells) if self.is_edge[i])

        # Bitboard masks (bit i <-> cell i) for fast set operations.
        n = size
        self.FULL = (1 << self.n_cells) - 1
        self.EDGE = sum(1 << i for i in self.edge_cells)
        self.COL0 = sum(1 << (r * n) for r in range(n))
        self.COLL = sum(1 << (r * n + n - 1) for r in range(n))
        self.EVEN = sum(((1 << n) - 1) << (r * n) for r in range(0, n, 2))
        self.ODD = sum(((1 << n) - 1) << (r * n) for r in range(1, n, 2))
        self.nbr_mask: List[int] = [sum(1 << j for j in nb) for nb in self.neighbors]

    # ------------------------------------------------------------------ geometry
    def _rc(self, i: int) -> Tuple[int, int]:
        return divmod(i, self.size)

    def index(self, r: int, c: int) -> int:
        return r * self.size + c

    def coords(self, i: int) -> Tuple[int, int]:
        return self._rc(i)

    def _compute_neighbors(self, i: int) -> Iterable[int]:
        r, c = self._rc(i)
        if r % 2 == 0:
            deltas = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]
        else:
            deltas = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]
        for dr, dc in deltas:
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.size and 0 <= cc < self.size:
                yield self.index(rr, cc)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def is_blocked(blocked: int, i: int) -> bool:
        return (blocked >> i) & 1 == 1

    def blocked_cells(self, blocked: int) -> List[int]:
        return [i for i in range(self.n_cells) if (blocked >> i) & 1]

    def free_neighbors(self, blocked: int, m: int) -> List[int]:
        return [n for n in self.neighbors[m] if not (blocked >> n) & 1]

    def distances_to_edge(self, blocked: int) -> List[float]:
        """Multi-source BFS from every free edge cell through free cells."""
        dist: List[float] = [INF] * self.n_cells
        q: deque = deque()
        for e in self.edge_cells:
            if not (blocked >> e) & 1:
                dist[e] = 0
                q.append(e)
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in self.neighbors[u]:
                if dist[v] == INF and not (blocked >> v) & 1:
                    dist[v] = du
                    q.append(v)
        return dist

    def expand(self, X: int) -> int:
        """Bitmask of all cells adjacent to at least one cell in X (hex odd-r layout)."""
        n = self.size
        y = ((X & ~self.COLL) << 1) | ((X & ~self.COL0) >> 1) | (X << n) | (X >> n)
        xe = X & self.EVEN & ~self.COL0
        xo = X & self.ODD & ~self.COLL
        y |= (xe >> (n + 1)) | (xe << (n - 1)) | (xo >> (n - 1)) | (xo << (n + 1))
        return y & self.FULL

    @staticmethod
    def bits(X: int) -> List[int]:
        out = []
        while X:
            low = X & -X
            out.append(low.bit_length() - 1)
            X ^= low
        return out

    def with_epsilon(self, epsilon: float) -> "TrapTheMouse":
        """Shallow copy sharing geometry, with a different mouse model."""
        other = object.__new__(TrapTheMouse)
        other.__dict__.update(self.__dict__)
        other.epsilon = epsilon
        return other

    # ------------------------------------------------------------------ MDP API
    def reset(self, n_blocks: Optional[int] = None, rng: Optional[random.Random] = None) -> State:
        """Mouse at the center plus a random set of pre-placed blockers."""
        rng = rng or self.rng
        if n_blocks is None:
            k = self.n_initial_blocks
            n_blocks = rng.randint(*k) if isinstance(k, tuple) else k
        candidates = [i for i in range(self.n_cells) if i != self.center]
        blocked = 0
        for i in rng.sample(candidates, n_blocks):
            blocked |= 1 << i
        return State(blocked, self.center)

    def legal_actions(self, state: State) -> List[int]:
        b, m = state
        return [i for i in range(self.n_cells) if i != m and not (b >> i) & 1]

    def greedy_and_free(self, blocked: int, m: int) -> Tuple[List[int], int]:
        """(F as an ordered list, G as a bitmask). G = F if no neighbor reaches an edge."""
        free = self.FULL & ~blocked
        F = [n for n in self.neighbors[m] if (free >> n) & 1]
        if not F:
            return F, 0
        Fmask = self.nbr_mask[m] & free
        frontier = self.EDGE & free
        visited = frontier
        while frontier and not (frontier & Fmask):
            frontier = self.expand(frontier) & free & ~visited
            visited |= frontier
        G = (frontier & Fmask) if frontier else Fmask
        return F, G

    def mouse_distribution(self, blocked: int, m: int, epsilon: Optional[float] = None) -> Dict[int, float]:
        """π(m' | B', m). Empty dict means the mouse is trapped."""
        F, G = self.greedy_and_free(blocked, m)
        if not F:
            return {}
        eps = self.epsilon if epsilon is None else epsilon
        nG = bin(G).count("1")
        u, g = eps / len(F), (1.0 - eps) / nG
        return {n: u + (g if (G >> n) & 1 else 0.0) for n in F}

    def transitions(self, state: State, action: int) -> List[Transition]:
        """Full distribution over outcomes of taking `action` in `state` (for planning)."""
        b, m = state
        if action == m or (b >> action) & 1:
            raise ValueError(f"illegal action {action}")
        b2 = b | (1 << action)
        dist = self.mouse_distribution(b2, m)
        if not dist:
            return [Transition(1.0, State(b2, m), 1.0, True)]
        out = []
        for m2, p in dist.items():
            if self.is_edge[m2]:
                out.append(Transition(p, State(b2, m2), -1.0, True))
            else:
                out.append(Transition(p, State(b2, m2), 0.0, False))
        return out

    def step(self, state: State, action: int, rng: Optional[random.Random] = None):
        """Sample one transition. Returns (next_state, reward, done, info)."""
        rng = rng or self.rng
        outcomes = self.transitions(state, action)
        x, acc = rng.random(), 0.0
        chosen = outcomes[-1]
        for t in outcomes:
            acc += t.prob
            if x < acc:
                chosen = t
                break
        info = {"winner": None}
        if chosen.done:
            info["winner"] = "player" if chosen.reward > 0 else "mouse"
        return chosen.next_state, chosen.reward, chosen.done, info

    # ------------------------------------------------------------------ display
    def render_ascii(self, state: State) -> str:
        b, m = state
        lines = []
        for r in range(self.size):
            row = " " if r % 2 else ""
            for c in range(self.size):
                i = self.index(r, c)
                row += "M " if i == m else ("# " if (b >> i) & 1 else ". ")
            lines.append(row.rstrip())
        return "\n".join(lines)


def play_episode(env: TrapTheMouse, policy, state: Optional[State] = None,
                 rng: Optional[random.Random] = None, max_steps: int = 10_000):
    """Run one game. `policy(env, state) -> action`. Returns (total_reward, n_steps, winner)."""
    state = state if state is not None else env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    total, steps = 0.0, 0
    while steps < max_steps:
        a = policy(env, state)
        state, r, done, info = env.step(state, a, rng)
        total += r
        steps += 1
        if done:
            return total, steps, info["winner"]
    return total, steps, None


if __name__ == "__main__":
    env = TrapTheMouse(epsilon=0.1, seed=0)
    s = env.reset()
    print(env.render_ascii(s))
