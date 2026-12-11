"""Reusable distance, voting, entropy and training-only transforms."""
from collections import Counter
from math import log2, sqrt
from bisect import bisect_right


def majority_vote(labels):
    """Resolve tied counts by first appearance."""
    return Counter(labels).most_common(1)[0][0]


def entropy(labels):
    """Shannon entropy in bits."""
    return -sum((n / len(labels)) * log2(n / len(labels))
                for n in Counter(labels).values())


def compute_euclidean_distance(a, b):
    """Numeric Euclidean distance."""
    return sqrt(sum((x - y)**2 for x, y in zip(a, b)))


class NumericTransform:
    """Fit min/max or quantile bin boundaries on training rows only."""
    def __init__(self, bins=None):
        self.bins = bins

    def fit(self, X):
        columns = [sorted(col) for col in zip(*X)]
        self.ranges = [(c[0], c[-1]) for c in columns]
        self.cuts = [sorted(set(c[len(c)*i//self.bins] for i in range(1, self.bins)))
                     for c in columns] if self.bins else None
        return self

    def transform(self, X):
        if self.cuts is not None:
            return [[bisect_right(cuts, v) for v, cuts in zip(row, self.cuts)] for row in X]
        return [[(v-lo)/(hi-lo) if hi != lo else 0.0
                 for v, (lo, hi) in zip(row, self.ranges)] for row in X]
