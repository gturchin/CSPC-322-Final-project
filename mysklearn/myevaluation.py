import random
from tabulate import tabulate


def _validate(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("True and predicted targets must be parallel")


def _divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _positive(y_true, labels, pos_label):
    if pos_label is not None:
        return pos_label
    classes = list(dict.fromkeys(y_true)) if labels is None else labels
    return classes[0] if classes else None


def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the precision (for binary classification). The precision is the ratio tp / (tp + fp)
        where tp is the number of true positives and fp the number of false positives.
        The precision is intuitively the ability of the classifier not to label as
        positive a sample that is negative. The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        precision(float): Precision of the positive class

    Notes:
        Loosely based on sklearn's precision_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """
    _validate(y_true, y_pred)
    positive = _positive(y_true, labels, pos_label)
    tp = sum(a == positive and b == positive for a, b in zip(y_true, y_pred))
    return _divide(tp, sum(b == positive for b in y_pred))


def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the recall (for binary classification). The recall is the ratio tp / (tp + fn) where tp is
        the number of true positives and fn the number of false negatives.
        The recall is intuitively the ability of the classifier to find all the positive samples.
        The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        recall(float): Recall of the positive class

    Notes:
        Loosely based on sklearn's recall_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    _validate(y_true, y_pred)
    positive = _positive(y_true, labels, pos_label)
    tp = sum(a == positive and b == positive for a, b in zip(y_true, y_pred))
    return _divide(tp, sum(a == positive for a in y_true))


def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the F1 score (for binary classification), also known as balanced F-score or F-measure.
        The F1 score can be interpreted as a harmonic mean of the precision and recall,
        where an F1 score reaches its best value at 1 and worst score at 0.
        The relative contribution of precision and recall to the F1 score are equal.
        The formula for the F1 score is: F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        f1(float): F1 score of the positive class

    Notes:
        Loosely based on sklearn's f1_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """
    precision = binary_precision_score(y_true, y_pred, labels, pos_label)
    recall = binary_recall_score(y_true, y_pred, labels, pos_label)
    return _divide(2 * precision * recall, precision + recall)


def accuracy_score(y_true, y_pred, normalize=True):
    _validate(y_true, y_pred)
    correct = sum(a == b for a, b in zip(y_true, y_pred))
    return _divide(correct, len(y_true)) if normalize else correct


def confusion_matrix(y_true, y_pred, labels):
    _validate(y_true, y_pred)
    return [[sum(a == actual and b == predicted for a, b in zip(y_true, y_pred))
             for predicted in labels] for actual in labels]


def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    if len(X) != len(y) or not 2 <= n_splits <= len(X):
        raise ValueError("Require parallel data and 2 <= n_splits <= sample count")
    groups = {}
    for index, label in enumerate(y):
        groups.setdefault(label, []).append(index)
    rng = random.Random(random_state)
    folds = [[] for _ in range(n_splits)]
    offset = 0
    for indices in groups.values():
        indices = indices[:]
        if shuffle:
            rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[(offset + position) % n_splits].append(index)
        offset = (offset + len(indices)) % n_splits
    pairs = []
    for fold in folds:
        held_out = set(fold)
        pairs.append(([i for i in range(len(X)) if i not in held_out], sorted(fold)))
    return pairs


def classification_report(y_true, y_pred, labels=None, output_dict=False):
    _validate(y_true, y_pred)
    labels = list(dict.fromkeys(y_true)) if labels is None else list(labels)
    report = {}
    for label in labels:
        report[str(label)] = {
            "precision": binary_precision_score(y_true, y_pred, pos_label=label),
            "recall": binary_recall_score(y_true, y_pred, pos_label=label),
            "f1-score": binary_f1_score(y_true, y_pred, pos_label=label),
            "support": y_true.count(label)}
    support = sum(y_true.count(label) for label in labels)
    if set(y_true + y_pred).issubset(set(labels)):
        report["accuracy"] = accuracy_score(y_true, y_pred)
    else:
        tp = sum(a == b and a in labels for a, b in zip(y_true, y_pred))
        precision = _divide(tp, sum(b in labels for b in y_pred))
        recall = _divide(tp, support)
        report["micro avg"] = {"precision": precision, "recall": recall,
                               "f1-score": _divide(2 * precision * recall, precision + recall),
                               "support": support}
    rows = [report[str(label)] for label in labels]
    for name, weights, denominator in [
            ("macro avg", [1] * len(labels), len(labels)),
            ("weighted avg", [r["support"] for r in rows], support)]:
        report[name] = {metric: _divide(sum(r[metric] * w for r, w in zip(rows, weights)), denominator)
                        for metric in ("precision", "recall", "f1-score")}
        report[name]["support"] = support
    if output_dict:
        return report
    table = []
    for label, metrics in report.items():
        if label == "accuracy":
            table.append([label, "", "", metrics, support])
        else:
            table.append([label] + [metrics[key] for key in
                                   ("precision", "recall", "f1-score", "support")])
    return tabulate(table, headers=["class", "precision", "recall", "f1-score", "support"], floatfmt=".4f")


def bootstrap_indices(n, random_state=None):
    """Return n sampled indices with replacement and unsampled OOB indices."""
    if n < 2:
        raise ValueError("Bootstrapping needs at least two rows")
    rng = random.Random(random_state)
    while True:
        train = rng.choices(range(n), k=n)
        oob = sorted(set(range(n)) - set(train))
        if oob:
            return train, oob


def stratified_holdout(y, random_state=None):
    """Random stratified one-third holdout, as row indices."""
    return stratified_kfold_split(y, y, n_splits=3,
                                  random_state=random_state, shuffle=True)[0]
