"""Python side of the browser version of Trap The Mouse.

Runs inside Pyodide in a web worker (see worker.js). The page sends
(function name, arguments) and gets back a JSON string. The game itself is the
same trapmouse package the desktop GUI uses.
"""

from __future__ import annotations

import json
import random

from trapmouse import game
from trapmouse.game import START_BLOCKS, optimal_blocks
from trapmouse.trap_env import TrapTheMouse

# Python runs several times slower in the browser, so give the exact solver a
# smaller budget here; past it the hint falls back to the planner.
game.EXACT_MAX_STATES = 15_000


class Game:
    def __init__(self):
        self.env = None
        self.state = None
        self.solvers = {}            # exact solvers by (size, epsilon), kept between games

    def view(self, **extra):
        b, m = self.state
        return {"size": self.env.size, "blocked": self.env.blocked_cells(b), "mouse": m, **extra}

    def new(self, size, seed=None):
        """Start a game: mouse in the center, a random number of blockers."""
        if self.env is None or self.env.size != size:
            self.env = TrapTheMouse(size=size)
            self.board_rng = random.Random(seed)
            self.mouse_rng = random.Random(None if seed is None else seed + 1)
        n_blocks = self.board_rng.randint(*START_BLOCKS[size])
        self.state = self.env.reset(n_blocks=n_blocks, rng=self.board_rng)
        return self.view()

    def play(self, action, eps):
        """Block a cell; the mouse then moves with randomness eps."""
        self.env.epsilon = eps
        self.state, _, done, info = self.env.step(self.state, action, self.mouse_rng)
        return self.view(done=done, winner=info["winner"])

    def hint(self, eps):
        cells, kind, win = optimal_blocks(self.env.with_epsilon(eps), self.state, self.solvers)
        return {"cells": cells, "kind": kind, "win": win}


GAME = Game()


def call(request: str) -> str:
    fn, args = json.loads(request)
    return json.dumps(getattr(GAME, fn)(*args))
