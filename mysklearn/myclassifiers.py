"""Custom course classifiers; no sklearn model implementations."""
import random
from collections import defaultdict
from mysklearn.myutils import entropy, majority_vote, compute_euclidean_distance
from mysklearn.myevaluation import accuracy_score, bootstrap_indices


class MyKNeighborsClassifier:
    """Lazy learner using Euclidean distance on normalized numeric inputs."""

    def __init__(self, n_neighbors=3):
        if n_neighbors < 1:
            raise ValueError("k must be positive")
        self.n_neighbors = n_neighbors

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        distances, indices = [], []
        for row in X_test:
            neighbors = sorted((compute_euclidean_distance(row, x), i)
                               for i, x in enumerate(self.X_train))[:self.n_neighbors]
            distances.append([d for d, _ in neighbors])
            indices.append([i for _, i in neighbors])
        return distances, indices

    def predict(self, X_test):
        return [majority_vote([self.y_train[i] for i in neighbors])
                for neighbors in self.kneighbors(X_test)[1]]


class MyDecisionTreeClassifier:
    """Categorical TDIDT using minimum weighted partition entropy."""

    def __init__(self, F=None, random_state=None):
        self.F = F
        self.random_state = random_state

    def fit(self, X_train, y_train):
        if not X_train or len(X_train) != len(y_train):
            raise ValueError("Training rows and labels must be nonempty and parallel")
        self.rng = random.Random(self.random_state)
        self.split_history = []
        self.tree = self._build(list(zip(X_train, y_train)), list(range(len(X_train[0]))))

    def _build(self, rows, remaining):
        labels = [label for _, label in rows]
        default = majority_vote(labels)
        if not remaining or len(set(labels)) == 1:
            return ("leaf", default)
        candidates = (self.rng.sample(remaining, min(self.F, len(remaining)))
                      if self.F is not None else remaining)

        def partition(attribute):
            groups = defaultdict(list)
            for row, label in rows:
                groups[row[attribute]].append((row, label))
            return groups

        def weighted_entropy(groups):
            return sum(len(group)/len(rows)*entropy([label for _, label in group])
                       for group in groups.values())

        partitions = {a: partition(a) for a in candidates}
        best = min(candidates, key=lambda a: (weighted_entropy(partitions[a]), a))
        self.split_history.append((tuple(candidates), best))
        rest = [a for a in remaining if a != best]
        return ("node", best, default,
                {value: self._build(group, rest) for value, group in partitions[best].items()})

    def predict(self, X_test):
        predictions = []
        for row in X_test:
            node = self.tree
            while node[0] == "node":
                _, attribute, default, children = node
                node = children.get(row[attribute], ("leaf", default))
            predictions.append(node[1])
        return predictions


class MyRandomForestClassifier:
    """Generate N bootstrap trees and retain the M best OOB scorers."""

    def __init__(self, N=20, M=7, F=2, random_state=None):
        if not 1 <= M <= N or F < 1:
            raise ValueError("Require 1 <= M <= N and F >= 1")
        self.N, self.M, self.F = N, M, F
        self.random_state = random_state
        self.trees = []

    def fit(self, X_train, y_train):
        if len(X_train) != len(y_train) or len(X_train) < 2:
            raise ValueError("Require at least two parallel training rows")
        rng = random.Random(self.random_state)
        trees = []
        self.validation_scores = []
        self.bootstrap_samples = []
        for _ in range(self.N):
            train, oob = bootstrap_indices(len(X_train), rng.randrange(2**32))
            self.bootstrap_samples.append((train, oob))
            tree = MyDecisionTreeClassifier(self.F, rng.randrange(2**32))
            tree.fit([X_train[i] for i in train], [y_train[i] for i in train])
            self.validation_scores.append(accuracy_score(
                [y_train[i] for i in oob], tree.predict([X_train[i] for i in oob])))
            trees.append(tree)
        self.selected_indices = sorted(range(self.N),
                                       key=lambda i: (-self.validation_scores[i], i))[:self.M]
        self.trees = [trees[i] for i in self.selected_indices]

    def predict(self, X_test):
        if not self.trees:
            raise ValueError("Forest must be fitted first")
        return [majority_vote(list(votes)) for votes in
                zip(*(tree.predict(X_test) for tree in self.trees))]
