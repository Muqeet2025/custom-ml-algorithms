import numpy as np
from src.metrics import gini_impurity
from src.metrics import gini_impurity, information_gain
from src.decision_tree import DecisionTreeClassifier
def test_best_split():
     x = np.array([[1],[2],[3],[4],])
     y = np.array([0,0,0,1])
     tree = DecisionTreeClassifier()
     x_left,y_left, x_right, y_right = tree._split(x,y,feature=0,threshold=2)
     assert np.array_equal(x_left, np.array([[1],[2]]))
     assert np.array_equal(y_left, np.array([0,0]))
     assert np.array_equal(x_right, np.array([[3],[4]]))
     assert np.array_equal(y_right, np.array([1,1]))
def test_best_split():
     x = np.array([[1],[2],[3],[4]])
     y = np.array([0,0,1,1])
     tree = DecisionTreeClassifier()
     feature, threshold, gain = tree._best_split(x,y)  
     assert feature == 0
     assert threshold == 2
     assert np.isclose(gain, 0.5) 
def test_tree_fit_and_predict():
    X = np.array([
        [1],
        [2],
        [3],
        [4]
    ])

    y = np.array([
        0,
        0,
        1,
        1
    ])


    tree = DecisionTreeClassifier(max_depth=3)

    tree.fit(X, y)

    predictions = tree.predict(X)

    assert np.array_equal(
        predictions,
        np.array([0, 0, 1, 1])
    )
def test_multi_feature_tree():
    X = np.array([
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

    tree = DecisionTreeClassifier(max_depth=3)

    tree.fit(X, y)

    predictions = tree.predict(X)

    assert np.array_equal(
        predictions,
        y
    )