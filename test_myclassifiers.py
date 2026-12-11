"""CPSC 322 final project tests for KNN, decision tree, and random forest."""

from mysklearn.myclassifiers import (
    MyDecisionTreeClassifier,
    MyKNeighborsClassifier,
    MyRandomForestClassifier,
)


X_TREE = [
    ["low", "acoustic"],
    ["low", "electronic"],
    ["high", "acoustic"],
    ["high", "electronic"],
    ["high", "acoustic"],
]
Y_TREE = ["folk", "techno", "folk", "techno", "folk"]

X_INTERVIEW = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"],
]
Y_INTERVIEW = [
    "False", "False", "True", "True", "True", "False", "True",
    "False", "True", "True", "True", "True", "True", "False",
]


def test_kneighbors_classifier_kneighbors():
    """Check hand-calculated Euclidean distances and neighbor indexes."""
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    X_train = [[0, 0], [3, 4], [6, 8], [12, 16]]
    classifier.fit(X_train, ["folk", "techno", "techno", "folk"])

    distances, indexes = classifier.kneighbors([[3, 4], [9, 12]])

    assert distances == [[0, 5, 5], [5, 5, 10]]
    assert indexes == [[1, 0, 2], [2, 3, 1]]


def test_kneighbors_classifier_predict():
    """Check that the majority of the three neighbors determines each label."""
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    X_train = [[0], [1], [2], [8], [9], [10]]
    y_train = ["techno", "folk", "folk", "techno", "techno", "folk"]
    classifier.fit(X_train, y_train)

    assert classifier.predict([[0], [10]]) == ["folk", "techno"]


def test_decision_tree_classifier_fit():
    """Check that the feature with pure genre groups becomes the root."""
    classifier = MyDecisionTreeClassifier()
    classifier.fit(X_TREE, Y_TREE)

    expected_tree = (
        "node", 1, "folk",
        {"acoustic": ("leaf", "folk"), "electronic": ("leaf", "techno")},
    )
    assert classifier.tree == expected_tree


def test_decision_tree_classifier_predict():
    """Check both learned branches and the default for an unseen value."""
    classifier = MyDecisionTreeClassifier()
    classifier.fit(X_TREE, Y_TREE)

    X_test = [["high", "electronic"], ["low", "acoustic"], ["low", "live"]]
    assert classifier.predict(X_test) == ["techno", "folk", "folk"]


def test_random_forest_classifier_fit():
    """Check bootstrap samples, split candidates, and the retained trees."""
    all_indexes = set(range(len(X_INTERVIEW)))
    for N, M, F in [(20, 7, 2), (9, 3, 1)]:
        classifier = MyRandomForestClassifier(N=N, M=M, F=F, random_state=42)
        classifier.fit(X_INTERVIEW, Y_INTERVIEW)

        assert len(classifier.bootstrap_samples) == N
        assert len(classifier.validation_scores) == N
        for train, validation in classifier.bootstrap_samples:
            assert len(train) == len(X_INTERVIEW)
            assert len(set(train)) < len(train)
            assert validation == sorted(all_indexes - set(train))

        assert len(classifier.trees) == M
        assert len(set(classifier.selected_indices)) == M
        retained_scores = [classifier.validation_scores[index] for index in classifier.selected_indices]
        assert retained_scores == sorted(classifier.validation_scores, reverse=True)[:M]

        for tree in classifier.trees:
            for candidates, best in tree.split_history:
                assert 1 <= len(candidates) <= F
                assert len(set(candidates)) == len(candidates)
                assert best in candidates


def test_random_forest_classifier_predict():
    """Train a small forest and check predictions on two separable genres."""
    classifier = MyRandomForestClassifier(N=7, M=3, F=1, random_state=42)
    X_train = [[0, 0]] * 4 + [[1, 1]] * 4
    classifier.fit(X_train, ["folk"] * 4 + ["techno"] * 4)

    assert classifier.predict([[1, 1], [0, 0]]) == ["techno", "folk"]


def test_random_forest_classifier_votes():
    """Check majority voting with different winners for two test rows."""
    class FixedTree:
        def __init__(self, predictions):
            self.predictions = predictions

        def predict(self, X_test):
            assert len(X_test) == len(self.predictions)
            return self.predictions

    classifier = MyRandomForestClassifier(N=3, M=3, F=1)
    classifier.trees = [
        FixedTree(["techno", "techno"]),
        FixedTree(["folk", "folk"]),
        FixedTree(["folk", "techno"]),
    ]

    assert classifier.predict([[0], [1]]) == ["folk", "techno"]


if __name__ == "__main__":
    test_kneighbors_classifier_kneighbors()
    test_kneighbors_classifier_predict()
    test_decision_tree_classifier_fit()
    test_decision_tree_classifier_predict()
    test_random_forest_classifier_fit()
    test_random_forest_classifier_predict()
    test_random_forest_classifier_votes()
    print("All 7 classifier tests passed.")
