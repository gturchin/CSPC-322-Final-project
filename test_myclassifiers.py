import pytest
from mysklearn.myclassifiers import MyKNeighborsClassifier, MyDecisionTreeClassifier, MyRandomForestClassifier
from mysklearn.myevaluation import bootstrap_indices, stratified_holdout
from mysklearn.myutils import entropy, majority_vote

X = [[i % 2, i % 3, i % 4] for i in range(60)]
y = ["a" if row[0] == 0 else "b" for row in X]

def test_bootstrap():
    train, val = bootstrap_indices(60, 42)
    assert len(train) == 60 and len(set(train)) < 60
    assert set(val) == set(range(60)) - set(train)
    assert bootstrap_indices(60, 42) == (train, val)

def test_stratified_holdout():
    train, test = stratified_holdout(y, 42)
    assert len(test) == 20 and len(train) == 40
    assert set(train).isdisjoint(test)
    assert [y[i] for i in test].count("a") == 10

def test_entropy_vote():
    assert entropy(["a", "b"]) == 1
    assert entropy(["a", "a"]) == 0
    assert majority_vote(["a","b","b"]) == "b"
    assert majority_vote(["b","a"]) == "b"

def test_knn():
    model = MyKNeighborsClassifier(2)
    model.fit([[0], [1], [8], [9]], ["a","a","b","b"])
    distances, indices = model.kneighbors([[0.5]])
    assert distances == [[0.5,0.5]] and indices == [[0,1]]
    assert model.predict([[0.5],[8.5]]) == ["a","b"]

def test_tree():
    model = MyDecisionTreeClassifier()
    model.fit(X,y)
    assert model.predict(X) == y
    assert model.predict([[9,0,0]]) == ["a"]

def test_forest_fit():
    model = MyRandomForestClassifier(N=20,M=7,F=2,random_state=42)
    model.fit(X,y)
    assert len(model.trees) == 7
    assert len(model.validation_scores) == 20
    assert model.selected_indices == sorted(range(20), key=lambda i: (-model.validation_scores[i],i))[:7]
    for tree in model.trees:
        assert all(len(candidates) <= 2 and chosen in candidates for candidates, chosen in tree.split_history)
    assert model.predict(X) == y
    other = MyRandomForestClassifier(N=20,M=7,F=2,random_state=42)
    other.fit(X,y)
    assert other.validation_scores == model.validation_scores

def test_forest_vote():
    class Stub:
        def __init__(self,label): self.label=label
        def predict(self, rows): return [self.label]*len(rows)
    model = MyRandomForestClassifier(N=3,M=3,F=1)
    model.trees = [Stub("a"),Stub("b"),Stub("b")]
    assert model.predict([[0],[1]]) == ["b","b"]

def test_bad_parameters():
    with pytest.raises(ValueError):
        MyRandomForestClassifier(N=2,M=3,F=1)

def test_forest_oob_scores_independent():
    model = MyRandomForestClassifier(9, 4, 2, 99)
    model.fit(X, y)
    from mysklearn.myevaluation import accuracy_score
    for tree, i in zip(model.trees, model.selected_indices):
        train, oob = model.bootstrap_samples[i]
        assert set(train).isdisjoint(oob)
        assert set(train) | set(oob) == set(range(len(X)))
        assert model.validation_scores[i] == accuracy_score(
            [y[j] for j in oob], tree.predict([X[j] for j in oob]))


def test_tree_multilevel():
    rows = [[0,0],[0,1],[1,0],[1,1]]
    labels = ["a","b","b","a"]
    model = MyDecisionTreeClassifier(F=1, random_state=1)
    model.fit(rows, labels)
    assert model.predict(rows) == labels
    assert len(model.split_history) == 3
    assert all(len(candidates) == 1 for candidates, _ in model.split_history)
