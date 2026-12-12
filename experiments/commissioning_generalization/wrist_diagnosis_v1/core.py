"""Standard-library finite observation model. No simulator or test labels here."""
from dataclasses import dataclass
from bisect import bisect_right
import math

ACTIONS = ('probe', 'joint5', 'joint7')
COST = {'probe': 5, 'joint5': 9, 'joint7': 9}  # half-second units
BASELINE = 4
PRIOR = (.12, .42, .42, .04)
CLASSES = ('normal', 'joint5_high', 'joint7_high', 'both_high')


def units(seconds):
    n = round(seconds * 2)
    if not math.isfinite(seconds) or abs(n / 2 - seconds) > 1e-8 or n < BASELINE:
        raise ValueError('Total budget must be >= 2 s and a multiple of 0.5 s')
    return n


def entropy(p):
    return -sum(x * math.log2(x) for x in p if x > 0)


@dataclass(frozen=True)
class Observation:
    action: str
    values: tuple
    safe: bool = True

    def __post_init__(self):
        if self.action not in ACTIONS or len(self.values) != 2:
            raise ValueError('Observation must contain an action and two public measurements')
        if not all(math.isfinite(x) for x in self.values):
            raise ValueError('Non-finite measurement')


class Model:
    """Mixture over fixed training-case prototypes, not independent class-only trials.

    Conditional reset independence is assumed GIVEN a prototype. Updating prototype
    weights preserves dependence from a case's persistent damping. Emissions are
    an estimated finite surrogate, not exact continuous physical probabilities.
    """
    def __init__(self, labels, prior, likelihood, cuts):
        self.labels = tuple(labels)
        self.prior = tuple(prior)
        self.likelihood = likelihood
        self.cuts = cuts
        if not labels or len(labels) != len(prior) or any(c not in range(4) for c in labels):
            raise ValueError('Invalid prototypes')
        if any(x < 0 for x in prior) or abs(sum(prior) - 1) > 1e-8:
            raise ValueError('Invalid prior')
        for a in ACTIONS:
            matrix = likelihood[a]
            if len(matrix) != len(labels) or not matrix:
                raise ValueError('Invalid emission dimensions')
            size = len(matrix[0])
            if any(len(row) != size or any(x < 0 for x in row) or abs(sum(row)-1) > 1e-8 for row in matrix):
                raise ValueError('Invalid emission probability')

    def classes(self, belief):
        p = [0.] * 4
        for label, weight in zip(self.labels, belief):
            p[label] += weight
        return tuple(p)

    def encode(self, observation):
        cuts = self.cuts[observation.action]
        return bisect_right(cuts[0], observation.values[0]) * (len(cuts[1]) + 1) + bisect_right(cuts[1], observation.values[1])

    def update(self, belief, action, outcome):
        weights = tuple(w * row[outcome] for w, row in zip(belief, self.likelihood[action]))
        z = sum(weights)
        if z <= 0:
            raise ValueError('Observation has zero probability under model')
        return tuple(w / z for w in weights)

    def branches(self, belief, action):
        for outcome in range(len(self.likelihood[action][0])):
            p = sum(w * row[outcome] for w, row in zip(belief, self.likelihood[action]))
            if p > 0:
                yield p, self.update(belief, action, outcome)

    def information(self, belief, action):
        return entropy(self.classes(belief)) - sum(p * entropy(self.classes(b)) for p, b in self.branches(belief, action))

    def to_dict(self):
        return {'labels': self.labels, 'prior': self.prior, 'likelihood': self.likelihood, 'cuts': self.cuts}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


def fit(rows, smoothing=0.25):
    """Training rows only, one persistent latent prototype per physical case."""
    if smoothing <= 0 or not rows or any(r['split'] != 'train' for r in rows):
        raise ValueError('Fit requires training-only records and positive smoothing')
    if any(r.get('failed') or not r.get('baseline_safe', False) for r in rows):
        raise ValueError('Training failures must be resolved explicitly; no silent dropping')
    labels = [r['label'] for r in rows]
    counts = [labels.count(c) for c in range(4)]
    if min(counts) == 0:
        raise ValueError('Training split must contain all four states; collect more cases')
    cuts = {}
    for a in ACTIONS:
        cuts[a] = []
        for j in range(2):
            v = sorted(o['values'][j] for r in rows for o in r['observations'][a])
            cuts[a].append(sorted(set((v[len(v)//3], v[2*len(v)//3]))))
    prior = [PRIOR[c] / counts[c] for c in labels]
    likelihood = {}
    for a in ACTIONS:
        size = (len(cuts[a][0])+1) * (len(cuts[a][1])+1)
        likelihood[a] = []
        for row in rows:
            tally = [smoothing] * size
            for obs in row['observations'][a]:
                if not obs['safe']:
                    raise ValueError('Unsafe training data: qualification required')
                i = bisect_right(cuts[a][0], obs['values'][0]) * (len(cuts[a][1])+1) + bisect_right(cuts[a][1], obs['values'][1])
                tally[i] += 1
            likelihood[a].append([x/sum(tally) for x in tally])
    return Model(labels, prior, likelihood, cuts)
