# Predicting Song Genres Using Audio Characteristics

William Xue and Grant Turchin, CPSC 322 (Data Science Algorithms)

We tried to predict a song's genre from its Spotify audio features, such as danceability, energy, acousticness and instrumentalness. We built three classifiers from scratch in the `mysklearn` package: k-nearest neighbors, a decision tree and a random forest. Then we compared how they did. The random forest came out on top at about 63.5% mean accuracy across five genres. The full write-up is in `technical_report.ipynb`.

## How to run it

From the root of the repo:

```sh
python -m pip install -r requirements.txt
python -m pytest -q                # unit tests
python sample_spotify.py           # rebuilds spotify-500-per-genre.csv from spotify-five-genres.csv
python train_classifiers.py        # reruns the experiments and writes classifier_results.json
jupyter notebook technical_report.ipynb
```

The notebook reads `classifier_results.json`, so you don't need to rerun the experiments to view the report. Rerunning `train_classifiers.py` takes a few minutes because of the larger random forests.

To check things in the course Docker image:

```sh
docker run --rm -v "$PWD:/project" -w /project continuumio/anaconda3:2024.06-1 python -m pytest -q
```

## How the project is organized

**Report and proposal**
- `technical_report.ipynb`: the final report (intro, EDA, classification results, conclusion, acknowledgments)
- `proposal.ipynb`: our original project proposal
- `classifier_report.ipynb`: an earlier draft of the classifier results, kept for reference

**Code**
- `mysklearn/myclassifiers.py`: `MyKNeighborsClassifier`, `MyDecisionTreeClassifier` and `MyRandomForestClassifier`
- `mysklearn/myevaluation.py`: stratified holdout split, bootstrapping, accuracy, precision/recall/F1 and confusion matrices
- `mysklearn/myutils.py`: entropy, majority vote and Euclidean distance helpers
- `sample_spotify.py`: cleans the five-genre data (drops rows with missing values and duplicate recordings) and samples 500 songs per genre
- `prepare_data.py`: loads the sampled CSV into the eight features and genre labels
- `train_classifiers.py`: runs every classifier on five seeded splits. Each split uses 2/3 for training and 1/3 for testing, and the test set is stratified.
- `run_experiments.py`: our first experiment script, run on the full dataset. It wrote the results in `results/`.

**Tests**
- `test_myclassifiers.py`, `test_myevaluation.py`: unit tests for the classifiers and the evaluation functions
- `tdd-red.txt`, `tdd-green.txt`: test output from before and after we wrote the random forest. They show the tests failed first and then passed. The commit history shows the same order.

**Data and results**
- `input_data/spotify.csv`: the original Spotify Tracks dataset
- `spotify-five-genres.csv`: the original data filtered down to our five genres
- `spotify-500-per-genre.csv`: the cleaned, balanced sample used in the report
- `classifier_results.json`: accuracies and confusion matrices for every run and setting in the report
- `results/`: output from the earlier `run_experiments.py` run

## Random forest

`MyRandomForestClassifier` takes the parameters `N`, `M` and `F`. `fit()` builds `N` trees on bootstrap samples of the training set. At each node a tree picks the best split by entropy, but it only looks at `F` randomly chosen attributes. Each tree is scored on its out-of-bag rows, and the `M` most accurate trees are kept. `predict()` takes a simple majority vote across those `M` trees. We got our best results with N = 100, M = 30, F = 2.

## Acknowledgments

The data comes from Maharshi Pandya's [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset). We reused William's KNN and evaluation code from PA4 and PA6. As the course requires, we're disclosing that we used AI tools on this project. OpenAI ChatGPT/Codex helped with the classifier code, tests, experiments and report drafts. Anthropic's Claude helped clean up this README and rerun the final notebook.
