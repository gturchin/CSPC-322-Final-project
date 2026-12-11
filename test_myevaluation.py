from mysklearn.myevaluation import accuracy_score, confusion_matrix, stratified_holdout
from mysklearn.myutils import NumericTransform


def test_metrics():
    assert accuracy_score(["a","b","b"], ["a","a","b"]) == 2/3
    assert confusion_matrix(["a","b","b"], ["a","a","b"], ["a","b"]) == [[1,0],[1,1]]


def test_transform_training_only():
    scale = NumericTransform().fit([[0,10],[2,10]])
    assert scale.transform([[4,10]]) == [[2.0,0.0]]
    bins = NumericTransform(2).fit([[0],[2],[4],[6]])
    assert bins.transform([[-1],[100]]) == [[0],[1]]


def test_split_reproducibility():
    y = ["a"] * 11 + ["b"] * 9 + ["c"] * 10
    train, test = stratified_holdout(y, 4)
    assert len(test) == 10
    assert sorted(train + test) == list(range(30))
    assert stratified_holdout(y, 4) == (train, test)
    assert stratified_holdout(y, 5) != (train, test)
