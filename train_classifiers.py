"""Train and compare the custom Spotify classifiers on repeated splits."""
import json
from pathlib import Path
from statistics import mean, stdev

from mysklearn.myclassifiers import (
    MyKNeighborsClassifier, MyDecisionTreeClassifier, MyRandomForestClassifier
)
from mysklearn.myevaluation import accuracy_score, confusion_matrix
from mysklearn.myutils import majority_vote
from prepare_data import FEATURES, prepare_data

K_VALUES = [3, 5, 7, 9, 15]
RF_SETTINGS = [
    (10, 3, 2), (20, 7, 2), (40, 10, 3), (80, 20, 4),
    (100, 30, 5), (100, 30, 2), (100, 50, 4)
]
SEEDS = [42, 43, 44, 45, 46]


def train_classifiers(random_state=42):
    """Evaluate all settings on one shared external stratified test split."""
    data = prepare_data(random_state=random_state)
    y_train, y_test = data["y_train"], data["y_test"]
    labels = sorted(set(y_train))
    results = {}

    def record(name, predictions):
        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels)
        }

    # One nearest-neighbor search serves every K on the same split.
    knn = MyKNeighborsClassifier(n_neighbors=max(K_VALUES))
    knn.fit(data["X_train_knn"], y_train)
    _, neighbors = knn.kneighbors(data["X_test_knn"])
    for k in K_VALUES:
        predictions = [majority_vote([y_train[i] for i in row[:k]])
                       for row in neighbors]
        record(f"KNN K={k}", predictions)

    tree = MyDecisionTreeClassifier()
    tree.fit(data["X_train_tree"], y_train)
    record("Decision Tree", tree.predict(data["X_test_tree"]))

    for n, m, f in RF_SETTINGS:
        forest = MyRandomForestClassifier(N=n, M=m, F=f, random_state=random_state)
        forest.fit(data["X_train_tree"], y_train)
        record(f"Random Forest N={n} M={m} F={f}",
               forest.predict(data["X_test_tree"]))

    return labels, results


def tune_classifiers():
    """Compare each configuration over five independently randomized splits."""
    runs = []
    for seed in SEEDS:
        labels, results = train_classifiers(seed)
        runs.append({"seed": seed, "results": results})
        print(f"Completed split {seed}", flush=True)

    summary = []
    for model in runs[0]["results"]:
        evaluations = [run["results"][model] for run in runs]
        scores = [result["accuracy"] for result in evaluations]
        matrix = [[sum(result["confusion_matrix"][i][j] for result in evaluations)
                   for j in range(len(labels))] for i in range(len(labels))]
        summary.append({
            "model": model,
            "mean_accuracy": mean(scores),
            "sample_sd": stdev(scores),
            "pooled_confusion_matrix": matrix
        })
    summary.sort(key=lambda row: row["mean_accuracy"], reverse=True)
    return {"features": FEATURES, "labels": labels, "runs": runs, "summary": summary}


if __name__ == "__main__":
    results = tune_classifiers()
    print("\nModel                                      Mean accuracy     SD")
    for row in results["summary"]:
        print(f"{row['model']:42} {row['mean_accuracy']:>12.2%} {row['sample_sd']:>8.2%}")
    print("\nConfusion matrix labels:", ", ".join(results["labels"]))
    for row in results["summary"]:
        print("\n" + row["model"])
        for counts in row["pooled_confusion_matrix"]:
            print(counts)
    output = Path(__file__).with_name("classifier_results.json")
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
