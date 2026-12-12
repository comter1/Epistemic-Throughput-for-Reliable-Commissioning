"""Selectors share a reader and objective. Exact means finite fitted model only."""
from functools import lru_cache
import time
from .core import ACTIONS, COST, entropy


class PlanningLimit(RuntimeError):
    pass


class Planner:
    def __init__(self, model, threshold=.95, seconds_penalty=.001, max_nodes=200000, timeout=10.):
        if not .5 < threshold <= 1 or seconds_penalty < 0 or max_nodes < 1 or timeout <= 0:
            raise ValueError('Invalid planning configuration')
        self.model, self.threshold = model, threshold
        self.penalty, self.max_nodes, self.timeout = seconds_penalty, max_nodes, timeout
        self.nodes = 0
        self.started = 0.

    def begin(self):
        self.started = time.perf_counter()
        self.nodes = 0

    def tick(self):
        self.nodes += 1
        if self.nodes > self.max_nodes or time.perf_counter()-self.started > self.timeout:
            raise PlanningLimit('Search limit reached; no exact optimality claim')

    def terminal(self, b):
        p = max(self.model.classes(b))
        # Expected correct full-state declaration, not just threshold crossing.
        return p if p >= self.threshold else 0.

    def legal(self, remaining):
        return [a for a in ACTIONS if COST[a] <= remaining]

    def greedy(self, b, remaining, information=False):
        legal = self.legal(remaining)
        if not legal:
            return None
        def score(a):
            ig = self.model.information(b, a) / (COST[a]/2)
            if information:
                return (ig, -COST[a])
            utility = sum(p*self.terminal(nb) for p, nb in self.model.branches(b, a)) - self.penalty*COST[a]/2
            return (utility, ig, -COST[a])
        # Greedy may use IG as a tie-break even when no immediate declaration is possible.
        return max(legal, key=score)

    def adaptive(self, b, remaining, depth=None):
        self.begin()
        @lru_cache(maxsize=None)
        def value(b, remaining, depth):
            self.tick()
            stop = self.terminal(b)
            if stop or depth == 0 or not self.legal(remaining):
                return stop, None
            candidates = []
            for a in self.legal(remaining):
                d = None if depth is None else depth-1
                q = sum(p*value(nb, remaining-COST[a], d)[0] for p, nb in self.model.branches(b, a))
                q -= self.penalty*COST[a]/2
                candidates.append((q, self.model.information(b, a)/COST[a], -COST[a], a))
            best = max(candidates)
            if depth is None and best[0] <= stop:
                return stop, None
            # Depth-limited receding horizon uses IG tie-break to escape zero-value leaves.
            return best[0], best[3]
        return value(tuple(b), remaining, depth)

    def fixed(self, b, remaining):
        """Optimal precommitted sequence with the SAME confidence-triggered early stop.

        Only acquisition order is nonadaptive; stopping/diagnosis uses observations.
        Enumeration includes all shorter prefixes, not just maximal sequences.
        """
        self.begin()
        @lru_cache(maxsize=None)
        def evaluate(b, sequence):
            self.tick()
            stop = self.terminal(b)
            if stop or not sequence:
                return stop
            a = sequence[0]
            return sum(p*evaluate(nb, sequence[1:]) for p, nb in self.model.branches(b, a)) - self.penalty*COST[a]/2
        best = (self.terminal(b), ())
        def walk(prefix, left):
            nonlocal best
            v = evaluate(tuple(b), prefix)
            if v > best[0] + 1e-12:
                best = (v, prefix)
            for a in self.legal(left):
                walk(prefix+(a,), left-COST[a])
        walk((), remaining)
        return best


def rule_action(history, remaining):
    """Original probe/route/repeat acquisition order, with common new diagnosis stop.

    NOT the original verification endpoint. After the two rechecks it stops.
    """
    if not history:
        return 'probe' if remaining >= COST['probe'] else None
    if len(history) >= 3:
        return None
    first = history[0]
    a = 'joint5' if first.values[0] >= first.values[1] else 'joint7'
    return a if COST[a] <= remaining else None
