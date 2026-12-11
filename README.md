# Predicting Song Genres Using Audio Characteristics

William Xue and Grant Turchin — CPSC 322

Custom KNN, categorical decision tree and random forest for multiclass Spotify genre prediction.

## Run
From the repository root in VS Code:
```sh
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiments.py
```

The experiment uses five provisional genres and nine audio features. Specify the final EDA-informed selection with `--genres` and `--features`. It uses the complete local CSV but filters these genres; it removes duplicate track IDs and conflicting labels before any splitting. Partner preprocessing can also supply a CSV with the same columns; pass its path using `--data`. Do not normalize or discretize the complete dataset before passing it in.

## Method
Each of five independent seeded runs stratifies one third into a held-out test set. Identical splits are used by all models. KNN uses min-max normalized numeric features. Both trees use five quantile bins, fitted only on the remainder, with unseen branch values falling back to the node's majority class. The forest builds N trees from bootstrap samples of the remainder and scores each on its out-of-bag rows, using randomly sampled F remaining attributes at every node to minimize weighted entropy. It retains the top M trees and predicts by unweighted majority vote. Ties use first appearance except entropy ties (lower feature index) and validation ties (generation order). This protocol compares settings across repeated held-out runs as required by the rubric, so the highest mean is a comparative estimate, not an independent final confirmation of tuned model accuracy.

Results: `results/classifier_results.json` contains per-run accuracy and confusion matrices, plus means, sample standard deviations and pooled matrices. Rows are true genres, columns predicted genres in the listed label order. The single tree is evaluated on exactly the same split and discretization as random forest.

## Files
- `mysklearn/`: algorithms, metrics and utilities.
- `test_myclassifiers.py`, `test_myevaluation.py`: automated tests.
- `tdd-red.txt`, `tdd-green.txt`: actual test runs before/after implementation; commit history records the test-first sequence.
- `input_data/spotify.csv`: original dataset.
- `run_experiments.py`: run all comparisons.
- `classifier_report.ipynb`: classifier results section for integration with partner's EDA.

## Acknowledgments
Dataset: [Maharshi Pandya, Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset).
William's CPSC 322 PA4 KNN interface and PA6 evaluation code were reused. OpenAI ChatGPT/Codex assisted with designing and writing classifier implementations, tests, experiments and documentation. Review and understand the code before submitting.

## Required course Docker check
With Docker Desktop running, verify using the required image:
```sh
docker run --rm -v "$PWD:/project" -w /project continuumio/anaconda3:2024.06-1 python -m pytest -q
```
The local Python tests passed; the Docker daemon was unavailable during development, so container verification is still needed.
