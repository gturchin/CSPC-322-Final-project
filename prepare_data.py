"""Prepare the Spotify dataset for the three custom classifiers."""
import csv
import math
from collections import Counter
from pathlib import Path

from mysklearn.myevaluation import stratified_holdout
from mysklearn.myutils import NumericTransform


FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "valence", "duration_ms"
]
TARGET = "track_genre"
DATA_PATH = Path(__file__).with_name("spotify-500-per-genre.csv")


def load_data(path=DATA_PATH):
    """Read the eight numeric features and genre labels."""
    X, y = [], []
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            values = [float(row[feature]) for feature in FEATURES]
            label = row[TARGET].strip()
            if not label or not all(math.isfinite(value) for value in values):
                raise ValueError("Missing or invalid feature or genre")
            X.append(values)
            y.append(label)
    return X, y


def prepare_data(path=DATA_PATH, random_state=42, bins=5):
    """Split first, then fit scaling and discretization on training rows only."""
    X, y = load_data(path)
    train, test = stratified_holdout(y, random_state)
    X_train = [X[i] for i in train]
    X_test = [X[i] for i in test]
    y_train = [y[i] for i in train]
    y_test = [y[i] for i in test]

    scaler = NumericTransform().fit(X_train)
    discretizer = NumericTransform(bins=bins).fit(X_train)

    return {
        "X_train_knn": scaler.transform(X_train),
        "X_test_knn": scaler.transform(X_test),
        "X_train_tree": discretizer.transform(X_train),
        "X_test_tree": discretizer.transform(X_test),
        "y_train": y_train,
        "y_test": y_test
    }


if __name__ == "__main__":
    data = prepare_data()
    print("Features:", ", ".join(FEATURES))
    print("Training:", len(data["y_train"]), dict(Counter(data["y_train"])))
    print("Testing:", len(data["y_test"]), dict(Counter(data["y_test"])))
    print("KNN example:", data["X_train_knn"][0])
    print("Tree example:", data["X_train_tree"][0])
