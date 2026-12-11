import numpy as np
from random_forest import (
    bootstrap_sample,
    random_feature_subset,
    RandomForestClassifier
)
def test_random_feature_subset():
    features = random_feature_subset(
    n_features = 5,
    max_features = 2
)
    assert len(features) == 2
    assert len(set(features)) == 2
    assert np.all(features < 5)
def test_bootstrap_sample():
    x = np.array([[1, 10],[2,20],[3,30],[4,40],[5,50]])
    y = np.array([0,0,1,1,1])
    x_sample, y_sample = bootstrap_sample(x, y)
    assert x_sample.shape == x.shape
    assert y_sample.shape == y.shape
def test_random_forest_fit_predict():
    x = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40],
        [5, 50],
        [6, 60]
    ])
    y = np.array([
        0,
        0,
        0,
        1,
        1,
        1
    ])
    forest = RandomForestClassifier(
        n_trees=5,
        max_depth=3
    )
    forest.fit(x, y)
    predictions = forest.predict(x)
    assert predictions.shape == y.shape


def test_random_forest_custom_max_features():
    x = np.array([
        [1, 10, 100],
        [2, 20, 200],
        [3, 30, 300],
        [4, 40, 400],
        [5, 50, 500],
        [6, 60, 600]
    ])
    y = np.array([0, 0, 0, 1, 1, 1])
    forest = RandomForestClassifier(
        n_trees=3,
        max_depth=3,
        max_features=2
    )

    forest.fit(x, y)

    assert forest.predict(x).shape == y.shape

