"""Phase 3: planners that use the mouse model π(m' | B', m).

  ExpectimaxPolicy  depth-limited expectimax (max over blockers, expectation
                    over mouse moves) with a fitted leaf value, transposition
                    cache and bound-based pruning
  RolloutPolicy     one-step rollout improvement of a base heuristic policy
  MCTSPolicy        UCT Monte Carlo tree search with chance nodes

All planners plan with `self.model(env)`, which is the true environment unless
`model_eps` is given (used to study a wrong or estimated mouse model).
"""

from __future__ import annotations

import math
import random

from trapmouse.features import FittedValue, candidate_actions, shortest_paths
from trapmouse.policies import Policy, make_policy
from trapmouse.trap_env import INF, State


class ExpectimaxPolicy(Policy):
    """V(s, 0) = h(s);  V(s, d) = max_a Σ_{s'} T(s'|s,a) [r + V(s', d-1)].

    depth   number of (player block, mouse move) rounds searched
    k       candidate blockers at the root; k_deep below the root
    value   path to the fitted leaf model (fit_value.py); default models/value_v2.json
    """

    def __init__(self, depth=2, k=10, k_deep=6, value=None, seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        self.fitted = FittedValue(value)
        self.depth, self.k, self.k_deep = int(depth), int(k), int(k_deep)
        self.reset()

    def reset(self):
        self.cache = {}
        self.leaf_cache = {}
        self.nodes = 0

    def leaf(self, env, s):
        key = (s.blocked, s.mouse)
        v = self.leaf_cache.get(key)
        if v is None:
            v = self.fitted(env, s.blocked, s.mouse)
            self.leaf_cache[key] = v
        return v

    def q_value(self, env, s, a, depth, alpha=-INF):
        """Expected value of blocking `a`; may return an upper bound <= alpha."""
        total, remaining = 0.0, 1.0
        for t in env.transitions(s, a):
            if t.done:
                v = t.reward
            elif depth == 1:
                v = self.leaf(env, t.next_state)
            else:
                v = self.value(env, t.next_state, depth - 1)
            total += t.prob * v
            remaining -= t.prob
            if total + remaining <= alpha:       # cannot beat the best action so far
                return total + remaining
        return total

    def value(self, env, s, depth):
        key = (s.blocked, s.mouse, depth)
        if key in self.cache:
            return self.cache[key]
        self.nodes += 1
        info = shortest_paths(env, s.blocked, s.mouse)
        if info.d == INF:
            v = 1.0
        else:
            best = -INF
            for a in candidate_actions(env, s.blocked, s.mouse, self.k_deep, info=info):
                q = self.q_value(env, s, a, depth, best)
                if q > best:
                    best = q
                    if best >= 1.0:
                        break
            v = best
        self.cache[key] = v
        return v

    def __call__(self, env, state):
        env = self.model(env)
        if len(self.cache) > 200_000:
            self.reset()
        b, m = state
        info = shortest_paths(env, b, m)
        cands = candidate_actions(env, b, m, self.k, info=info)
        best, best_a = -INF, []
        for a in cands:
            q = self.q_value(env, state, a, self.depth, best - 1e-12)
            if q > best + 1e-12:
                best, best_a = q, [a]
            elif abs(q - best) <= 1e-12:
                best_a.append(a)
        return self.rng.choice(best_a)


class RolloutPolicy(Policy):
    """For each candidate blocker, simulate n games that follow `base` afterwards;
    pick the blocker with the best average return. Common random numbers: rollout
    j uses the same random seed for every candidate."""

    def __init__(self, base="block_ahead:k=3", n=16, k=8, seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        self.base_spec, self.n, self.k = base, int(n), int(k)
        self.base = make_policy(base.replace(";", ","), seed=seed)

    def rollout(self, env, s, a, rng):
        self.base.rng = rng
        s, r, done, _ = env.step(s, a, rng)
        while not done:
            s, r, done, _ = env.step(s, self.base(env, s), rng)
        return r

    def __call__(self, env, state):
        env = self.model(env)
        cands = candidate_actions(env, state.blocked, state.mouse, self.k)
        seeds = [self.rng.random() for _ in range(self.n)]
        def avg(a):
            return sum(self.rollout(env, state, a, random.Random(sd)) for sd in seeds) / self.n
        return self.argmax(cands, key=avg)


class MCTSPolicy(Policy):
    """UCT over player decision nodes with sampled mouse moves.

    iters    simulations per move
    c        UCB exploration constant (values are in [-1, 1])
    k        candidate blockers per node
    leaf     "fitted"    = evaluate new nodes with the fitted leaf model,
             "rollout"   = play `base` to the end of the game
    value    path to the fitted leaf model (fit_value.py); default models/value_v2.json
    gamma    discount per block. With gamma < 1 the search maximizes
             E[gamma^T · 1(win)], T = blocks until the mouse is trapped, so of two
             equally safe plans it prefers the faster one. Needs leaf="fitted".
    The tree (a transposition table keyed by state) is kept between moves.
    """

    def __init__(self, iters=300, c=1.0, k=10, leaf="fitted", base="block_ahead:k=3",
                 value=None, gamma=1.0, seed=None, model_eps=None):
        super().__init__(seed, model_eps)
        if leaf not in ("fitted", "rollout"):
            raise ValueError('leaf must be "fitted" or "rollout"')
        self.fitted = FittedValue(value)
        self.gamma = float(gamma)
        if self.gamma < 1.0 and (leaf != "fitted" or self.fitted.turn_w is None):
            raise ValueError('gamma < 1 needs leaf="fitted" and a model fitted with turn weights')
        self.iters, self.c, self.k, self.leaf_mode = int(iters), float(c), int(k), leaf
        self.base = make_policy(base.replace(";", ","), seed=seed)
        self.reset()

    def reset(self):
        self.N = {}      # state -> visits
        self.Na = {}     # state -> {a: visits}
        self.Wa = {}     # state -> {a: total value}
        self.T = {}      # (state, a) -> transitions
        self.cands = {}

    def discounted_leaf(self, env, s, enclosed):
        """Estimate of E[gamma^T · 1(win)] from s, mapped to [-1, 1]."""
        if enclosed:
            from trapmouse.endgame import estimate_turns
            p, turns = 1.0, estimate_turns(shortest_paths(env, s.blocked, s.mouse).region.bit_count())
        else:
            p, turns = self.fitted.win_and_turns(env, s.blocked, s.mouse)
        return 2.0 * p * self.gamma ** turns - 1.0

    def evaluate_leaf(self, env, s):
        if self.gamma < 1.0:
            return self.discounted_leaf(env, s, False)
        if self.leaf_mode == "rollout":
            self.base.rng = self.rng
            r, done = 0.0, False
            while not done:
                s, r, done, _ = env.step(s, self.base(env, s), self.rng)
            return r
        return self.fitted(env, s.blocked, s.mouse)

    def sample(self, env, s, a):
        key = (s, a)
        ts = self.T.get(key)
        if ts is None:
            ts = self.T[key] = env.transitions(s, a)
        x, acc = self.rng.random(), 0.0
        for t in ts:
            acc += t.prob
            if x < acc:
                return t
        return ts[-1]

    def simulate(self, env, root):
        path, s = [], root
        while True:
            if s not in self.N:                     # expand
                info = shortest_paths(env, s.blocked, s.mouse)
                self.N[s] = 1
                if info.d == INF:
                    v = 1.0 if self.gamma >= 1.0 else self.discounted_leaf(env, s, True)
                    self.cands[s] = []
                else:
                    self.cands[s] = candidate_actions(env, s.blocked, s.mouse, self.k, info=info)
                    self.Na[s] = {a: 0 for a in self.cands[s]}
                    self.Wa[s] = {a: 0.0 for a in self.cands[s]}
                    v = self.evaluate_leaf(env, s)
                break
            if not self.cands[s]:                  # enclosed: known win
                v = 1.0 if self.gamma >= 1.0 else self.discounted_leaf(env, s, True)
                break
            n, na, wa = self.N[s], self.Na[s], self.Wa[s]
            a = None
            for x in self.cands[s]:
                if na[x] == 0:
                    a = x
                    break
            if a is None:
                logn = math.log(n)
                a = max(self.cands[s], key=lambda x: wa[x] / na[x] + self.c * math.sqrt(logn / na[x]))
            path.append((s, a))
            t = self.sample(env, s, a)
            if t.done:
                v = t.reward
                break
            s = t.next_state
        g = self.gamma
        for (ps, a) in reversed(path):
            if g < 1.0:                 # one more block: discount in win-probability units
                v = g * (v + 1.0) - 1.0
            self.N[ps] += 1
            self.Na[ps][a] += 1
            self.Wa[ps][a] += v

    def __call__(self, env, state):
        env = self.model(env)
        if len(self.N) > 300_000:
            self.reset()
        if shortest_paths(env, state.blocked, state.mouse).d == INF:
            # already enclosed: any block next to the mouse keeps the win
            return self.rng.choice(env.free_neighbors(state.blocked, state.mouse))
        for _ in range(self.iters):
            self.simulate(env, state)
        na = self.Na[state]
        return self.argmax(self.cands[state], key=lambda a: (na[a], self.Wa[state][a] / max(na[a], 1)))
