import numpy as np


def gini_impurity(y):
    """
    Calculate the Gini impurity of a set of class labels.

    Parameters
    ----------
    y : np.ndarray
        Array containing class labels.

    Returns
    -------
    float
        Gini impurity.
    """
    if len(y) == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    gini = 1.0 - np.sum(probabilities ** 2)
    return float(gini)


def information_gain(parent, left_child, right_child):
    """
    Calculate Information Gain for a split.

    Parameters
    ----------
    parent : np.ndarray
        Labels before the split.

    left_child : np.ndarray
        Labels in the left child.

    right_child : np.ndarray
        Labels in the right child.

    Returns
    -------
    float
        Information gain of the split.
    """

    if len(parent) == 0:
        return 0.0

    parent_gini = gini_impurity(parent)
    left_gini = gini_impurity(left_child)
    right_gini = gini_impurity(right_child)

    # Calculate the weighted average of the child Gini impurities
    n_parent = len(parent)
    n_left = len(left_child)
    n_right = len(right_child)

    if n_parent == 0:
        return 0.0

    weighted_avg_gini = (n_left * left_gini + n_right * right_gini) / n_parent

    # Information gain is the reduction in Gini impurity
    return float(parent_gini - weighted_avg_gini)

