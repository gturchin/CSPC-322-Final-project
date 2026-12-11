"""Run repeatable classifier comparisons on raw Spotify data."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from mysklearn.myclassifiers import MyKNeighborsClassifier, MyDecisionTreeClassifier, MyRandomForestClassifier
from mysklearn.myevaluation import stratified_holdout, accuracy_score, confusion_matrix
from mysklearn.myutils import NumericTransform

GENRES = ["classical", "hip-hop", "metal", "country", "electronic"]
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]
SETTINGS = [(10, 3, 2), (20, 7, 2), (40, 10, 3), (80, 20, 5), (100, 30, 7)]


def load_data(path, genres=GENRES, features=FEATURES):
    """Drop invalid rows and all IDs with conflicting selected genre labels."""
    tracks = {}
    conflicts = set()
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            label = row["track_genre"]
            if label not in genres or not row["track_id"]:
                continue
            try:
                values = [float(row[f]) for f in features]
            except (ValueError, TypeError):
                continue
            import math
            if not all(math.isfinite(v) for v in values):
                continue
            key = row["track_id"]
            if key in tracks and tracks[key][1] != label:
                conflicts.add(key)
            tracks.setdefault(key, (values, label))
    pairs = [value for key, value in tracks.items() if key not in conflicts]
    return [x for x, _ in pairs], [y for _, y in pairs]


def evaluate(X, y, seeds=range(5), settings=SETTINGS):
    """Use identical external splits for all models; fit transforms on remainder."""
    labels = sorted(set(y))
    runs = []
    for seed in seeds:
        train, test = stratified_holdout(y, seed)
        xtrain, xtest = [X[i] for i in train], [X[i] for i in test]
        ytrain, ytest = [y[i] for i in train], [y[i] for i in test]
        scale = NumericTransform().fit(xtrain)
        discretize = NumericTransform(bins=5).fit(xtrain)
        scaled = scale.transform(xtrain), scale.transform(xtest)
        binned = discretize.transform(xtrain), discretize.transform(xtest)
        models = [("KNN k=3", MyKNeighborsClassifier(3), scaled),
                  ("Single tree", MyDecisionTreeClassifier(), binned)]
        models += [(f"RF N={n} M={m} F={f}", MyRandomForestClassifier(n,m,f,seed), binned)
                   for n,m,f in settings]
        for name, model, (a,b) in models:
            model.fit(a, ytrain)
            pred = model.predict(b)
            runs.append(dict(model=name, seed=seed, accuracy=accuracy_score(ytest,pred),
                             confusion_matrix=confusion_matrix(ytest,pred,labels)))
            print(seed, name, round(runs[-1]["accuracy"],4), flush=True)
    summary = []
    for name in dict.fromkeys(r["model"] for r in runs):
        rows = [r for r in runs if r["model"] == name]
        scores = [r["accuracy"] for r in rows]
        matrix = [[sum(r["confusion_matrix"][i][j] for r in rows)
                   for j in range(len(labels))] for i in range(len(labels))]
        summary.append(dict(model=name, mean_accuracy=mean(scores),
                            sd=stdev(scores) if len(scores)>1 else 0,
                            pooled_confusion_matrix=matrix))
    return dict(labels=labels, runs=runs, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="input_data/spotify.csv")
    parser.add_argument("--out", default="results/classifier_results.json")
    parser.add_argument("--genres", nargs="+", default=GENRES)
    parser.add_argument("--features", nargs="+", default=FEATURES)
    args = parser.parse_args()
    X,y = load_data(args.data,args.genres,args.features)
    if set(y) != set(args.genres):
        raise ValueError("Missing one or more requested genres")
    results = evaluate(X,y)
    results.update(genres=args.genres,features=args.features,counts=dict(Counter(y)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2)+"\n")
