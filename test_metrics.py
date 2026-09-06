import numpy as np
from src.metrics import gini_impurity
from src.metrics import gini_impurity, information_gain
def test_pure_node():
    y = np.array([0,0,0,0])
    assert gini_impurity(y) == 0.0
def test_balanced_binary_classes():
    y = np.array([0,0,1,1])
    assert gini_impurity(y) == 0.5
def test_unbalanced_classes():
    y = np.array([0,0,0,0,1])
    assert np.isclose( gini_impurity(y), 0.32)
def test_empty_array():
    y = np.array([])
    assert gini_impurity(y) == 0.0
def test_information_gain():
    parent = np.array([0,0,0,1,1,1])
    left = np.array([0,0,0])
    right = np.array([1,1,1])
    gain = information_gain(parent, left, right)
    assert np.isclose(gain, 0.5)
def test_information_gain_no_improvement():
    parent = np.array([0, 0, 1, 1])
    left = np.array([0, 1])
    right = np.array([0, 1])

    gain = information_gain(parent, left, right)

    assert np.isclose(gain, 0.0)